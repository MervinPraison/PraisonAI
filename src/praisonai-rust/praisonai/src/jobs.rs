//! Async client for the PraisonAI Jobs server.
//!
//! ```no_run
//! use praisonai::jobs::{JobSubmitRequest, JobsClient};
//!
//! #[tokio::main]
//! async fn main() -> Result<(), praisonai::jobs::JobsError> {
//!     let key = std::env::var("PRAISONAI_JOBS_API_KEY").ok();
//!     let client = JobsClient::new("http://127.0.0.1:8005", key.as_deref())?;
//!     let request = JobSubmitRequest::builder("Summarize the report").build();
//!     let job = client.submit(&request, Some("report-summary-42")).await?;
//!     let status = client.status(&job.job_id).await?;
//!     println!("{:?}", status.status);
//!     Ok(())
//! }
//! ```

use std::time::Duration;

use reqwest::{
    header::{HeaderName, LOCATION, RETRY_AFTER},
    redirect::Policy,
    Client, Method, RequestBuilder, Response, StatusCode, Url,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;
use tokio::time::{sleep, timeout, Instant};

/// Failure to configure the client, send a request, or read a response.
#[derive(Debug, Error)]
pub enum JobsError {
    /// The configured base URL is invalid.
    #[error(
        "Jobs base URL must be an absolute HTTP(S) URL without credentials, query, or fragment"
    )]
    InvalidBaseUrl,
    /// The job identifier cannot be used as a URL path segment.
    #[error("Jobs job ID must be nonempty and cannot be a dot segment")]
    InvalidJobId,
    /// The request could not be sent or the response body could not be read.
    #[error(transparent)]
    Transport(#[from] reqwest::Error),
    /// The server returned a non-success HTTP status.
    #[error(
        "Jobs API returned HTTP {status}: {body}{}",
        .retry_after.as_deref().map(|value| format!(" (Retry-After: {value})")).unwrap_or_default()
    )]
    Http {
        /// HTTP status returned by the server.
        status: StatusCode,
        /// Response body, including any FastAPI error detail.
        body: String,
        /// Server-provided Retry-After header, when present.
        retry_after: Option<String>,
    },
    /// A successful response did not contain the expected JSON.
    #[error("Invalid Jobs API response: {0}")]
    Decode(#[from] serde_json::Error),
}

impl JobsError {
    /// How long to wait before repeating a request that failed for a passing
    /// reason, or `None` if repeating it cannot help.
    fn retry_delay(&self) -> Option<Duration> {
        let seconds = match self {
            Self::Transport(error) => {
                // reqwest calls a body that breaks off a decoding error. Bad
                // JSON is not among them: that is `Self::Decode`.
                let lost = error.is_request() || error.is_body() || error.is_decode();
                (lost || error.is_timeout()).then_some(1)?
            }
            Self::Http {
                status,
                retry_after,
                ..
            } => match status.as_u16() {
                408 | 429 | 502..=504 => retry_after
                    .as_deref()
                    .and_then(|value| value.trim().parse().ok())
                    .unwrap_or(1),
                _ => return None,
            },
            _ => return None,
        };
        Some(Duration::from_secs(seconds.max(1)))
    }
}

/// Body accepted by the Jobs submission endpoint.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobSubmitRequest {
    /// Prompt or task for the agent.
    pub prompt: String,
    /// Agent YAML path on the server.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_file: Option<String>,
    /// Inline agent YAML.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_yaml: Option<String>,
    /// Recipe to execute.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recipe_name: Option<String>,
    /// Recipe configuration overrides.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recipe_config: Option<Map<String, Value>>,
    /// Framework override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub framework: Option<String>,
    /// Additional execution configuration.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config: Option<Map<String, Value>>,
    /// URL that receives completion results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub webhook_url: Option<String>,
    /// Job execution timeout in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeout: Option<i64>,
    /// Session for conversation continuity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Body idempotency key, overridden by a nonempty request header.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
}

impl JobSubmitRequest {
    /// Starts a request with the required prompt. Omitted options use server defaults.
    ///
    /// ```
    /// use praisonai::jobs::JobSubmitRequest;
    ///
    /// let request = JobSubmitRequest::builder("Summarize the report")
    ///     .timeout(120)
    ///     .build();
    /// assert_eq!(request.timeout, Some(120));
    /// ```
    pub fn builder(prompt: impl Into<String>) -> JobSubmitRequestBuilder {
        JobSubmitRequestBuilder(Self {
            prompt: prompt.into(),
            ..Self::default()
        })
    }
}

/// Configures the optional fields of a job submission.
pub struct JobSubmitRequestBuilder(JobSubmitRequest);

impl JobSubmitRequestBuilder {
    /// Agent YAML path on the server.
    pub fn agent_file(mut self, value: impl Into<String>) -> Self {
        self.0.agent_file = Some(value.into());
        self
    }

    /// Inline agent YAML.
    pub fn agent_yaml(mut self, value: impl Into<String>) -> Self {
        self.0.agent_yaml = Some(value.into());
        self
    }

    /// Recipe to execute.
    pub fn recipe_name(mut self, value: impl Into<String>) -> Self {
        self.0.recipe_name = Some(value.into());
        self
    }

    /// Recipe configuration overrides.
    pub fn recipe_config(mut self, value: Map<String, Value>) -> Self {
        self.0.recipe_config = Some(value);
        self
    }

    /// Framework override.
    pub fn framework(mut self, value: impl Into<String>) -> Self {
        self.0.framework = Some(value.into());
        self
    }

    /// Additional execution configuration.
    pub fn config(mut self, value: Map<String, Value>) -> Self {
        self.0.config = Some(value);
        self
    }

    /// URL that receives completion results.
    pub fn webhook_url(mut self, value: impl Into<String>) -> Self {
        self.0.webhook_url = Some(value.into());
        self
    }

    /// Job execution timeout in seconds.
    pub fn timeout(mut self, value: i64) -> Self {
        self.0.timeout = Some(value);
        self
    }

    /// Session for conversation continuity.
    pub fn session_id(mut self, value: impl Into<String>) -> Self {
        self.0.session_id = Some(value.into());
        self
    }

    /// Body idempotency key, overridden by a nonempty request header.
    pub fn idempotency_key(mut self, value: impl Into<String>) -> Self {
        self.0.idempotency_key = Some(value.into());
        self
    }

    /// Returns the configured submission request.
    pub fn build(self) -> JobSubmitRequest {
        self.0
    }
}

/// Current state of a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    /// Waiting for an executor.
    Queued,
    /// Execution is in progress.
    Running,
    /// Execution completed successfully.
    Succeeded,
    /// Execution failed.
    Failed,
    /// Execution was cancelled.
    Cancelled,
}

/// Filters and pagination for listing jobs.
#[derive(Debug, Default, Serialize)]
pub struct JobListOptions {
    /// Restrict results to this state.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<JobStatus>,
    /// Restrict results to this session.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// One-based page number. Defaults to 1 on the server.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page: Option<u64>,
    /// Jobs per page, between 1 and 100. Defaults to 20 on the server.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_size: Option<u64>,
}

/// An accepted submission.
#[derive(Debug, Serialize, Deserialize)]
pub struct JobSubmitResponse {
    /// Unique job identifier.
    pub job_id: String,
    /// Current job state.
    pub status: JobStatus,
    /// Creation timestamp as returned by the server.
    pub created_at: String,
    /// Status URL advertised by the server.
    pub poll_url: String,
    /// Event-stream URL advertised by the server.
    pub stream_url: String,
    /// Location response header, when present.
    #[serde(default, skip_serializing_if = "Option::is_none", skip_deserializing)]
    pub location: Option<String>,
    /// Raw Retry-After response header, when present.
    #[serde(default, skip_serializing_if = "Option::is_none", skip_deserializing)]
    pub retry_after: Option<String>,
}

/// Progress reported by the executor.
#[derive(Debug, Serialize, Deserialize)]
pub struct JobProgress {
    /// Percentage complete.
    pub percentage: f64,
    /// Current step description.
    pub current_step: Option<String>,
    /// Number of completed steps.
    pub steps_completed: i64,
    /// Total number of steps.
    pub steps_total: Option<i64>,
}

/// Current status and progress for a job.
#[derive(Debug, Serialize, Deserialize)]
pub struct JobStatusResponse {
    /// Unique job identifier.
    pub job_id: String,
    /// Current job state.
    pub status: JobStatus,
    /// Creation timestamp as returned by the server.
    pub created_at: String,
    /// Start timestamp.
    pub started_at: Option<String>,
    /// Completion timestamp.
    pub completed_at: Option<String>,
    /// Execution progress.
    pub progress: JobProgress,
    /// Current agent identifier.
    pub agent_id: Option<String>,
    /// Trace run identifier.
    pub run_id: Option<String>,
    /// Conversation session identifier.
    pub session_id: Option<String>,
    /// Execution error reported by the server.
    pub error: Option<String>,
    /// Suggested seconds until the next status request.
    pub retry_after: Option<u64>,
}

/// Final state and output for a completed job.
#[derive(Debug, Serialize, Deserialize)]
pub struct JobResultResponse {
    /// Unique job identifier.
    pub job_id: String,
    /// Current job state.
    pub status: JobStatus,
    /// Creation timestamp as returned by the server.
    pub created_at: String,
    /// Start timestamp.
    pub started_at: Option<String>,
    /// Completion timestamp.
    pub completed_at: Option<String>,
    /// Job output as arbitrary JSON.
    pub result: Option<Value>,
    /// Server-provided URL for a large result.
    pub result_url: Option<String>,
    /// Execution metrics.
    pub metrics: Option<Map<String, Value>>,
    /// Elapsed execution time in seconds.
    pub duration_seconds: Option<f64>,
    /// Execution error reported by the server.
    pub error: Option<String>,
}

/// A page of jobs and the total count matching the filters.
#[derive(Debug, Serialize, Deserialize)]
pub struct JobListResponse {
    /// Jobs on this page.
    pub jobs: Vec<JobStatusResponse>,
    /// Total jobs matching the filters.
    pub total: u64,
    /// Current page.
    pub page: u64,
    /// Configured page size.
    pub page_size: u64,
}

/// Reusable async HTTP client for one Jobs server.
#[derive(Clone)]
pub struct JobsClient {
    http: Client,
    runs_url: Url,
    api_key: Option<String>,
}

impl JobsClient {
    /// Creates a client with a 30-second total timeout and optional bearer API key.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid base URL or HTTP client setup failure.
    pub fn new(base_url: &str, api_key: Option<&str>) -> Result<Self, JobsError> {
        Self::with_request_timeout(base_url, api_key, Duration::from_secs(30))
    }

    /// Creates a client with a custom timeout for each HTTP request, including its body.
    ///
    /// The job execution timeout is configured separately by [JobSubmitRequest].
    ///
    /// ```
    /// use std::time::Duration;
    /// use praisonai::jobs::JobsClient;
    ///
    /// let client = JobsClient::with_request_timeout(
    ///     "http://127.0.0.1:8005", None, Duration::from_secs(10),
    /// )?;
    /// # Ok::<(), praisonai::jobs::JobsError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid base URL or HTTP client setup failure.
    pub fn with_request_timeout(
        base_url: &str,
        api_key: Option<&str>,
        request_timeout: Duration,
    ) -> Result<Self, JobsError> {
        let mut runs_url = Url::parse(base_url).map_err(|_| JobsError::InvalidBaseUrl)?;
        if !matches!(runs_url.scheme(), "http" | "https")
            || runs_url.host_str().is_none()
            || !runs_url.username().is_empty()
            || runs_url.password().is_some()
            || runs_url.query().is_some()
            || runs_url.fragment().is_some()
        {
            return Err(JobsError::InvalidBaseUrl);
        }
        runs_url
            .path_segments_mut()
            .expect("HTTP URL has path segments")
            .pop_if_empty()
            .extend(["api", "v1", "runs"]);
        Ok(Self {
            http: Client::builder()
                .redirect(Policy::none())
                .retry(reqwest::retry::never())
                .timeout(request_timeout)
                .build()?,
            runs_url,
            // A variable that is set but empty means "no key".
            api_key: api_key
                .map(str::trim)
                .filter(|key| !key.is_empty())
                .map(str::to_owned),
        })
    }

    /// Submits a job. A nonempty header key takes precedence over the body's key.
    ///
    /// # Errors
    ///
    /// Returns an error when the request fails, the server rejects it, or the response is invalid.
    pub async fn submit(
        &self,
        body: &JobSubmitRequest,
        idempotency_key: Option<&str>,
    ) -> Result<JobSubmitResponse, JobsError> {
        let mut request = self.http.post(self.runs_url.clone()).json(body);
        if let Some(key) = idempotency_key {
            request = request.header("Idempotency-Key", key);
        }
        let response = self.send(request).await?;
        let location = header_value(&response, LOCATION);
        let retry_after = header_value(&response, RETRY_AFTER);
        let submission = serde_json::from_slice(&response.bytes().await?)?;
        Ok(JobSubmitResponse {
            location,
            retry_after,
            ..submission
        })
    }

    /// Lists a page of jobs using the given filters.
    ///
    /// ```no_run
    /// use praisonai::jobs::{JobListOptions, JobsClient};
    ///
    /// #[tokio::main]
    /// async fn main() -> Result<(), praisonai::jobs::JobsError> {
    ///     let key = std::env::var("PRAISONAI_JOBS_API_KEY").ok();
    ///     let client = JobsClient::new("http://127.0.0.1:8005", key.as_deref())?;
    ///     let page = client.list(&JobListOptions::default()).await?;
    ///     println!("{}", page.total);
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error when the request fails, the server rejects it, or the response is invalid.
    pub async fn list(&self, options: &JobListOptions) -> Result<JobListResponse, JobsError> {
        self.send_json(self.http.get(self.runs_url.clone()).query(options))
            .await
    }

    /// Retrieves the current state of a job.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid ID, request failure, server rejection, or invalid response.
    pub async fn status(&self, job_id: &str) -> Result<JobStatusResponse, JobsError> {
        self.job_request(Method::GET, job_id, None).await
    }

    /// Polls immediately and returns the first succeeded, failed, or cancelled status.
    ///
    /// The total wait includes HTTP response bodies and delays between polls. A positive
    /// server `retry_after` controls the next poll, with a one-second interval otherwise.
    /// Returns `Ok(None)` when the local deadline expires. Waiting never cancels the job,
    /// and can be repeated.
    ///
    /// Once the job has been seen, polls that fail for a passing reason (connection
    /// errors, request timeouts, HTTP 408, 429, 502, 503 and 504) are repeated until the
    /// deadline, so a server restart does not end a long wait.
    ///
    /// ```no_run
    /// use std::time::Duration;
    /// use praisonai::jobs::JobsClient;
    ///
    /// # async fn example() -> Result<(), praisonai::jobs::JobsError> {
    /// let jobs = JobsClient::new("http://127.0.0.1:8005", None)?;
    /// if let Some(job) = jobs.wait("run_123", Duration::from_secs(60)).await? {
    ///     println!("{:?}", job.status);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Any error of the first poll, so that a wrong URL fails at once. Later, errors
    /// that repeating cannot fix, or the last one if polls still fail at the deadline.
    pub async fn wait(
        &self,
        job_id: &str,
        max_wait: Duration,
    ) -> Result<Option<JobStatusResponse>, JobsError> {
        let started = Instant::now();
        let mut seen = false;
        let mut last_error = None;
        let outcome = timeout(max_wait, async {
            while started.elapsed() < max_wait {
                let delay = match self.status(job_id).await {
                    Ok(job) => {
                        seen = true;
                        last_error = None;
                        match job.status {
                            JobStatus::Succeeded | JobStatus::Failed | JobStatus::Cancelled => {
                                return Ok(Some(job));
                            }
                            JobStatus::Queued | JobStatus::Running => {
                                Duration::from_secs(job.retry_after.unwrap_or(1).max(1))
                            }
                        }
                    }
                    Err(error) => match error.retry_delay() {
                        Some(delay) if seen => {
                            last_error = Some(error);
                            delay
                        }
                        _ => return Err(error),
                    },
                };
                sleep(delay).await;
            }
            Ok(None)
        })
        .await
        .unwrap_or(Ok(None));
        match (outcome, last_error) {
            (Ok(None), Some(error)) => Err(error),
            (outcome, _) => outcome,
        }
    }

    /// Retrieves a terminal job's result. The server returns HTTP 409 while it is still running or queued.
    ///
    /// ```no_run
    /// use praisonai::jobs::JobsClient;
    ///
    /// #[tokio::main]
    /// async fn main() -> Result<(), praisonai::jobs::JobsError> {
    ///     let key = std::env::var("PRAISONAI_JOBS_API_KEY").ok();
    ///     let client = JobsClient::new("http://127.0.0.1:8005", key.as_deref())?;
    ///     let result = client.result("run_123").await?;
    ///     println!("{:?}", result.result);
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid ID, request failure, server rejection, or invalid response.
    pub async fn result(&self, job_id: &str) -> Result<JobResultResponse, JobsError> {
        self.job_request(Method::GET, job_id, Some("result")).await
    }

    /// Requests cancellation and returns the resulting job state.
    ///
    /// ```no_run
    /// use praisonai::jobs::JobsClient;
    ///
    /// #[tokio::main]
    /// async fn main() -> Result<(), praisonai::jobs::JobsError> {
    ///     let key = std::env::var("PRAISONAI_JOBS_API_KEY").ok();
    ///     let client = JobsClient::new("http://127.0.0.1:8005", key.as_deref())?;
    ///     let job = client.cancel("run_123").await?;
    ///     println!("{:?}", job.status);
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid ID, request failure, server rejection, or invalid response.
    pub async fn cancel(&self, job_id: &str) -> Result<JobStatusResponse, JobsError> {
        self.job_request(Method::POST, job_id, Some("cancel")).await
    }

    async fn job_request<T: DeserializeOwned>(
        &self,
        method: Method,
        job_id: &str,
        action: Option<&str>,
    ) -> Result<T, JobsError> {
        if matches!(job_id, "" | "." | "..") {
            return Err(JobsError::InvalidJobId);
        }
        let mut url = self.runs_url.clone();
        url.path_segments_mut()
            .expect("HTTP URL has path segments")
            .extend(std::iter::once(job_id).chain(action));
        self.send_json(self.http.request(method, url)).await
    }

    async fn send_json<T: DeserializeOwned>(
        &self,
        request: RequestBuilder,
    ) -> Result<T, JobsError> {
        let response = self.send(request).await?;
        Ok(serde_json::from_slice(&response.bytes().await?)?)
    }

    async fn send(&self, mut request: RequestBuilder) -> Result<Response, JobsError> {
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let response = request.send().await?;
        let status = response.status();
        if !status.is_success() {
            let retry_after = header_value(&response, RETRY_AFTER);
            return Err(JobsError::Http {
                status,
                body: response.text().await?,
                retry_after,
            });
        }
        Ok(response)
    }
}

fn header_value(response: &Response, name: HeaderName) -> Option<String> {
    response
        .headers()
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}
