//! Async client for the PraisonAI Jobs server.
//!
//! ```no_run
//! use praisonai::jobs::{JobSubmitRequest, JobsClient};
//!
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let key = std::env::var("PRAISONAI_JOBS_API_KEY").ok();
//! let client = JobsClient::new("http://127.0.0.1:8005", key.as_deref())?;
//! let job = client.submit(&JobSubmitRequest {
//!     prompt: "Summarize the report".into(),
//!     ..Default::default()
//! }, Some("report-summary-42")).await?;
//! let status = client.status(&job.job_id).await?;
//! println!("{:?}", status.status);
//! # Ok(())
//! # }
//! ```

use reqwest::{redirect::Policy, Client, Method, RequestBuilder, StatusCode, Url};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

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
    #[error("Jobs API returned HTTP {status}: {body}")]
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

/// Body accepted by the Jobs submission endpoint.
#[derive(Debug, Default, Serialize, Deserialize)]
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
    /// Creates a client with an optional bearer API key and reverse-proxy path prefix.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid base URL or HTTP client setup failure.
    pub fn new(base_url: &str, api_key: Option<&str>) -> Result<Self, JobsError> {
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
            http: Client::builder().redirect(Policy::none()).build()?,
            runs_url,
            api_key: api_key.map(str::to_owned),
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
        self.send(request).await
    }

    /// Lists a page of jobs using the given filters.
    ///
    /// # Errors
    ///
    /// Returns an error when the request fails, the server rejects it, or the response is invalid.
    pub async fn list(&self, options: &JobListOptions) -> Result<JobListResponse, JobsError> {
        self.send(self.http.get(self.runs_url.clone()).query(options))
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

    /// Retrieves a terminal job's result. The server returns HTTP 409 while it is still running or queued.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid ID, request failure, server rejection, or invalid response.
    pub async fn result(&self, job_id: &str) -> Result<JobResultResponse, JobsError> {
        self.job_request(Method::GET, job_id, Some("result")).await
    }

    /// Requests cancellation and returns the resulting job state.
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
        self.send(self.http.request(method, url)).await
    }

    async fn send<T: DeserializeOwned>(&self, mut request: RequestBuilder) -> Result<T, JobsError> {
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let response = request.send().await?;
        let status = response.status();
        if !status.is_success() {
            let retry_after = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            return Err(JobsError::Http {
                status,
                body: response.text().await?,
                retry_after,
            });
        }
        Ok(serde_json::from_slice(&response.bytes().await?)?)
    }
}
