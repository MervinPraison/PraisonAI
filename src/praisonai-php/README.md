# PraisonAI Jobs client for PHP

Requires PHP 8.1 or later and the cURL and JSON extensions. Add this package to a Composer project and load `vendor/autoload.php`.

```php
use PraisonAI\Jobs\Client;
use PraisonAI\Jobs\ApiException;

$client = new Client('http://127.0.0.1:8005', getenv('PRAISONAI_JOBS_API_KEY') ?: null);
try {
    $job = $client->submit('Summarize this topic', ['session_id' => 'session-1'], 'unique-request-1');
    $status = $client->status($job['job_id']);
    $jobs = $client->list(status: 'running', page: 1, pageSize: 20);
    // Once terminal, retrieve the result; otherwise it may return HTTP 409.
    $result = $client->result($job['job_id']);
    // To request cancellation instead: $client->cancel($job['job_id']);
} catch (ApiException $e) {
    echo $e->statusCode, ': ', $e->responseBody;
}
```

The base URL may include a reverse-proxy path prefix; omit `/api/v1/runs`. The API key is sent as a Bearer token. Supply a stable idempotency key when retrying a submission; the server also accepts `idempotency_key` in the options body. Options map to the server's `JobSubmitRequest` fields, including `agent_file`, `agent_yaml`, `recipe_name`, `recipe_config`, `framework`, `config`, `webhook_url`, `timeout`, and `session_id`. Response fields are returned as associative arrays without polling or automatic retries. Non-2xx responses throw `ApiException` with status and raw body; transport failures and invalid JSON throw exceptions. Use HTTPS for remote servers.

Run offline checks with `php tests/run.php`.
