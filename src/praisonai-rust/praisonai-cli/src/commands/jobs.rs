//! Jobs server commands

use std::{num::NonZeroU64, time::Duration};

use anyhow::{Context, Result};
use clap::Subcommand;
use praisonai::jobs::{JobListOptions, JobStatus, JobSubmitRequest, JobsClient};

use crate::output;

#[derive(Subcommand)]
pub enum JobAction {
    /// Submit a run using a JSON request body
    Submit {
        /// Path to the JSON request body
        request: std::path::PathBuf,
        /// Optional Idempotency-Key header
        #[arg(long)]
        idempotency_key: Option<String>,
    },
    /// List runs
    List {
        /// Filter by queued, running, succeeded, failed, or cancelled
        #[arg(long)]
        status: Option<String>,
        /// Filter by session ID
        #[arg(long)]
        session_id: Option<String>,
        /// One-based page number
        #[arg(long)]
        page: Option<u64>,
        /// Number of runs per page
        #[arg(long)]
        page_size: Option<u64>,
    },
    /// Get the status of a run
    Status { job_id: String },
    /// Wait for a run to succeed, fail, or be cancelled
    Wait {
        job_id: String,
        /// Total local wait, including HTTP requests and polling delays
        #[arg(long, value_name = "SECONDS", default_value = "60")]
        timeout: NonZeroU64,
    },
    /// Get the result of a completed run
    Result { job_id: String },
    /// Cancel a pending or running job
    Cancel { job_id: String },
}

/// Run one Jobs command and print the server's answer as JSON.
pub async fn run(
    base_url: &str,
    request_timeout: Option<NonZeroU64>,
    action: JobAction,
) -> Result<()> {
    let key = std::env::var("PRAISONAI_JOBS_API_KEY").ok();
    let client = match request_timeout {
        Some(seconds) => JobsClient::with_request_timeout(
            base_url,
            key.as_deref(),
            Duration::from_secs(seconds.get()),
        ),
        None => JobsClient::new(base_url, key.as_deref()),
    }?;
    let output = match action {
        JobAction::Submit {
            request,
            idempotency_key,
        } => {
            let body: JobSubmitRequest = {
                let file = request.display();
                let content = tokio::fs::read(&request)
                    .await
                    .with_context(|| format!("cannot read {file}"))?;
                serde_json::from_slice(&content)
                    .with_context(|| format!("invalid job request {file}"))?
            };
            serde_json::to_value(client.submit(&body, idempotency_key.as_deref()).await?)?
        }
        JobAction::List {
            status,
            session_id,
            page,
            page_size,
        } => {
            let status = status
                .map(|value| serde_json::from_value(value.into()))
                .transpose()
                .context("invalid --status")?;
            let options = JobListOptions {
                status,
                session_id,
                page,
                page_size,
            };
            serde_json::to_value(client.list(&options).await?)?
        }
        JobAction::Status { job_id } => serde_json::to_value(client.status(&job_id).await?)?,
        JobAction::Wait { job_id, timeout } => {
            let status = client
                .wait(&job_id, Duration::from_secs(timeout.get()))
                .await?
                .ok_or_else(|| anyhow::anyhow!("Timed out waiting for job {job_id}"))?;
            let printed = output::answer_line(&serde_json::to_string_pretty(&status)?).await;
            anyhow::ensure!(
                status.status == JobStatus::Succeeded,
                "Job {job_id} ended with status {:?}",
                status.status
            );
            // Reported last: a closed stdout must not hide a failed job.
            return printed;
        }
        JobAction::Result { job_id } => serde_json::to_value(client.result(&job_id).await?)?,
        JobAction::Cancel { job_id } => serde_json::to_value(client.cancel(&job_id).await?)?,
    };
    output::answer_line(&serde_json::to_string_pretty(&output)?).await
}
