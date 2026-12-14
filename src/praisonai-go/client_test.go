package praisonai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestJobsLifecycle(t *testing.T) {
	const prefix = "/team%20a/jobs/api/v1/runs"
	const jobID = "run_sample"
	const status = `{"job_id":"run_sample","status":"running","created_at":"2026-01-02T03:04:05Z","progress":{"percentage":42.5,"steps_total":4},"retry_after":5}`

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer test-key" {
			t.Error("missing bearer key")
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		switch r.Method + " " + r.URL.EscapedPath() {
		case "POST " + prefix:
			var body SubmitRequest
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil ||
				body.Prompt != "hello" || body.RecipeName != "demo" || body.Timeout != 60 ||
				body.IdempotencyKey != "body-key" || r.Header.Get("Idempotency-Key") != "header-key" ||
				r.Header.Get("Content-Type") != "application/json" {
				t.Errorf("unexpected submit request: body=%+v, decode error=%v", body, err)
			}
			w.Header().Set("Location", prefix+"/"+jobID)
			w.Header().Set("Retry-After", "2")
			w.WriteHeader(http.StatusAccepted)
			io.WriteString(w, `{"job_id":"run_sample","status":"queued","created_at":"2026-01-02T03:04:05Z","poll_url":"/api/v1/runs/run_sample","stream_url":"/api/v1/runs/run_sample/stream"}`)
		case "GET " + prefix:
			query := r.URL.Query()
			if query.Get("status") != "running" || query.Get("session_id") != "s+a&b" ||
				query.Get("page") != "2" || query.Get("page_size") != "7" {
				t.Errorf("unexpected query: %v", query)
			}
			io.WriteString(w, `{"jobs":[`+status+`],"total":8,"page":2,"page_size":7}`)
		case "GET " + prefix + "/" + jobID:
			io.WriteString(w, status)
		case "GET " + prefix + "/" + jobID + "/result":
			io.WriteString(w, `{"job_id":"run_sample","status":"succeeded","result":[true,9007199254740993],"metrics":{"tokens":12},"duration_seconds":1.5}`)
		case "POST " + prefix + "/" + jobID + "/cancel":
			io.WriteString(w, `{"job_id":"run_sample","status":"cancelled","progress":{"percentage":42.5}}`)
		default:
			t.Errorf("unexpected route: %s %s", r.Method, r.URL.EscapedPath())
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	client, err := NewClient(server.URL+"/team%20a/jobs/", "test-key", server.Client())
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	submitted, err := client.Submit(ctx, SubmitRequest{
		Prompt: "hello", RecipeName: "demo", Timeout: 60, IdempotencyKey: "body-key",
	}, "header-key")
	if err != nil || submitted.JobID != jobID || submitted.Status != StatusQueued ||
		submitted.Location != prefix+"/"+jobID || submitted.RetryAfter != "2" ||
		submitted.StreamURL != "/api/v1/runs/run_sample/stream" || submitted.CreatedAt.Year() != 2026 {
		t.Fatalf("submit = %+v, %v", submitted, err)
	}
	listed, err := client.List(ctx, ListOptions{Status: StatusRunning, SessionID: "s+a&b", Page: 2, PageSize: 7})
	if err != nil || listed.Total != 8 || listed.Page != 2 || listed.PageSize != 7 ||
		len(listed.Jobs) != 1 || listed.Jobs[0].JobID != jobID {
		t.Fatalf("list = %+v, %v", listed, err)
	}
	current, err := client.Status(ctx, jobID)
	if err != nil || current.Status != StatusRunning || current.Progress.Percentage != 42.5 ||
		current.Progress.StepsTotal == nil || *current.Progress.StepsTotal != 4 ||
		current.RetryAfter == nil || *current.RetryAfter != 5 || current.CompletedAt != nil {
		t.Fatalf("status = %+v, %v", current, err)
	}
	result, err := client.Result(ctx, jobID)
	if err != nil || result.Status != StatusSucceeded || string(result.Result) != "[true,9007199254740993]" ||
		string(result.Metrics["tokens"]) != "12" {
		t.Fatalf("result = %+v, %v", result, err)
	}
	cancelled, err := client.Cancel(ctx, jobID)
	if err != nil || cancelled.Status != StatusCancelled {
		t.Fatalf("cancel = %+v, %v", cancelled, err)
	}
}

func TestJobCompletionTimestamps(t *testing.T) {
	utc := time.Date(2026, 12, 14, 11, 5, 29, 614779000, time.UTC)
	for _, tt := range []struct {
		name, timestamp string
		want            *time.Time
		wantError       bool
	}{
		{"reconciled", `,"completed_at":"2026-12-14T11:05:29.614779"`, &utc, false},
		{"UTC", `,"completed_at":"2026-12-14T11:05:29.614779Z"`, &utc, false},
		{"offset", `,"completed_at":"2026-12-14T19:05:29.614779+08:00"`, &utc, false},
		{"null", `,"completed_at":null`, nil, false},
		{"missing", "", nil, false},
		{"invalid", `,"completed_at":"invalid"`, nil, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			payload := `{"job_id":"run_sample","status":"failed"` + tt.timestamp + `}`
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/api/v1/runs" {
					io.WriteString(w, `{"jobs":[`+payload+`]}`)
					return
				}
				io.WriteString(w, payload)
			}))
			defer server.Close()

			client, err := NewClient(server.URL, "", server.Client())
			if err != nil {
				t.Fatal(err)
			}
			ctx := context.Background()
			check := func(endpoint string, got *time.Time, err error) {
				t.Helper()
				if (err != nil) != tt.wantError {
					t.Errorf("%s: unexpected error: %v", endpoint, err)
				} else if !tt.wantError && ((got == nil) != (tt.want == nil) ||
					got != nil && (!got.Equal(*tt.want) || tt.name == "reconciled" && got.Location() != time.UTC)) {
					t.Errorf("%s: completed_at = %v, want %v", endpoint, got, tt.want)
				}
			}

			status, err := client.Status(ctx, "run_sample")
			if err != nil {
				check("status", nil, err)
			} else {
				check("status", status.CompletedAt, nil)
			}
			result, err := client.Result(ctx, "run_sample")
			if err != nil {
				check("result", nil, err)
			} else {
				check("result", result.CompletedAt, nil)
			}
			page, err := client.List(ctx, ListOptions{})
			if err != nil {
				check("list", nil, err)
			} else if len(page.Jobs) != 1 {
				t.Errorf("list: got %d jobs, want 1", len(page.Jobs))
			} else {
				check("list", page.Jobs[0].CompletedAt, nil)
			}
		})
	}
}

func TestHTTPErrorAndCancellation(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.EscapedPath() {
		case "/api/v1/runs":
			w.Header().Set("Retry-After", "9")
			w.WriteHeader(http.StatusServiceUnavailable)
			io.WriteString(w, `{"detail":"Job queue is full; retry later."}`)
		case "/api/v1/runs/pending/result":
			w.WriteHeader(http.StatusConflict)
			io.WriteString(w, `{"detail":"Job is not complete."}`)
		case "/api/v1/runs/a%2Fb":
			w.WriteHeader(http.StatusNotFound)
			io.WriteString(w, `{"detail":"Job not found."}`)
		default:
			t.Errorf("unexpected route: %s", r.URL.EscapedPath())
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	defer server.Close()

	client, err := NewClient(server.URL, "", nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	_, err = client.Submit(ctx, SubmitRequest{Prompt: "hello"}, "")
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusServiceUnavailable ||
		apiErr.RetryAfter != "9" || string(apiErr.Body) != `{"detail":"Job queue is full; retry later."}` {
		t.Fatalf("submit error = %v", err)
	}
	_, err = client.Result(ctx, "pending")
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusConflict {
		t.Fatalf("result error = %v", err)
	}
	_, err = client.Status(ctx, "a/b")
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusNotFound {
		t.Fatalf("status error = %v", err)
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := client.List(cancelled, ListOptions{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled HTTP request returned %v", err)
	}
}
