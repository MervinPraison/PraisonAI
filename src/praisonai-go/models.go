package praisonai

import (
	"encoding/json"
	"time"
)

// JobStatus is the lifecycle state returned by the Jobs API.
type JobStatus string

const (
	StatusQueued    JobStatus = "queued"
	StatusRunning   JobStatus = "running"
	StatusSucceeded JobStatus = "succeeded"
	StatusFailed    JobStatus = "failed"
	StatusCancelled JobStatus = "cancelled"
)

// SubmitRequest is the JSON body for job submission. Timeout is in seconds.
type SubmitRequest struct {
	Prompt         string         `json:"prompt"`
	AgentFile      string         `json:"agent_file,omitempty"`
	AgentYAML      string         `json:"agent_yaml,omitempty"`
	RecipeName     string         `json:"recipe_name,omitempty"`
	RecipeConfig   map[string]any `json:"recipe_config,omitempty"`
	Framework      string         `json:"framework,omitempty"`
	Config         map[string]any `json:"config,omitempty"`
	WebhookURL     string         `json:"webhook_url,omitempty"`
	Timeout        int            `json:"timeout,omitempty"`
	SessionID      string         `json:"session_id,omitempty"`
	IdempotencyKey string         `json:"idempotency_key,omitempty"`
}

// SubmitResponse includes the server's polling URLs and response headers.
type SubmitResponse struct {
	JobID      string    `json:"job_id"`
	Status     JobStatus `json:"status"`
	CreatedAt  time.Time `json:"created_at"`
	PollURL    string    `json:"poll_url"`
	StreamURL  string    `json:"stream_url"`
	Location   string    `json:"-"`
	RetryAfter string    `json:"-"`
}

// JobProgress describes completed work and the current step.
type JobProgress struct {
	Percentage     float64 `json:"percentage"`
	CurrentStep    *string `json:"current_step"`
	StepsCompleted int     `json:"steps_completed"`
	StepsTotal     *int    `json:"steps_total"`
}

// StatusResponse is the current job state. RetryAfter is in seconds.
type StatusResponse struct {
	JobID       string      `json:"job_id"`
	Status      JobStatus   `json:"status"`
	Progress    JobProgress `json:"progress"`
	CreatedAt   time.Time   `json:"created_at"`
	StartedAt   *time.Time  `json:"started_at"`
	CompletedAt *time.Time  `json:"completed_at"`
	AgentID     *string     `json:"agent_id"`
	RunID       *string     `json:"run_id"`
	SessionID   *string     `json:"session_id"`
	Error       *string     `json:"error"`
	RetryAfter  *int        `json:"retry_after"`
}

func (r *StatusResponse) UnmarshalJSON(data []byte) error {
	type response StatusResponse
	wire := struct {
		*response
		CompletedAt *completionTime `json:"completed_at"`
	}{(*response)(r), (*completionTime)(r.CompletedAt)}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	r.CompletedAt = (*time.Time)(wire.CompletedAt)
	return nil
}

// ResultResponse is the final state of a succeeded, failed, or cancelled job.
// Result can contain any JSON value.
type ResultResponse struct {
	JobID           string                     `json:"job_id"`
	Status          JobStatus                  `json:"status"`
	Result          json.RawMessage            `json:"result"`
	ResultURL       *string                    `json:"result_url"`
	Metrics         map[string]json.RawMessage `json:"metrics"`
	CreatedAt       time.Time                  `json:"created_at"`
	StartedAt       *time.Time                 `json:"started_at"`
	CompletedAt     *time.Time                 `json:"completed_at"`
	DurationSeconds *float64                   `json:"duration_seconds"`
	Error           *string                    `json:"error"`
}

func (r *ResultResponse) UnmarshalJSON(data []byte) error {
	type response ResultResponse
	wire := struct {
		*response
		CompletedAt *completionTime `json:"completed_at"`
	}{(*response)(r), (*completionTime)(r.CompletedAt)}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	r.CompletedAt = (*time.Time)(wire.CompletedAt)
	return nil
}

type completionTime time.Time

func (t *completionTime) UnmarshalJSON(data []byte) error {
	err := (*time.Time)(t).UnmarshalJSON(data)
	if err == nil {
		return nil
	}

	// SQLite restart reconciliation can serialize a UTC completion time without a zone.
	var value string
	if json.Unmarshal(data, &value) != nil {
		return err
	}
	parsed, parseErr := time.Parse("2006-01-02T15:04:05", value)
	if parseErr != nil {
		return err
	}
	*t = completionTime(parsed)
	return nil
}

// ListOptions filters the collection. Zero values use the server defaults.
type ListOptions struct {
	Status    JobStatus
	SessionID string
	Page      int
	PageSize  int
}

// ListResponse is a page of job states and the total matching count.
type ListResponse struct {
	Jobs     []StatusResponse `json:"jobs"`
	Total    int              `json:"total"`
	Page     int              `json:"page"`
	PageSize int              `json:"page_size"`
}
