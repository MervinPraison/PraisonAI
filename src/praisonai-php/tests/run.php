<?php
declare(strict_types=1);

require __DIR__ . '/../src/ApiException.php';
require __DIR__ . '/../src/Client.php';

use PraisonAI\Jobs\ApiException;
use PraisonAI\Jobs\Client;

function check(bool $condition, string $message): void {
    if (!$condition) { throw new RuntimeException($message); }
}

$requests = [];
$response = [202, '{"job_id":"run_1","status":"queued"}'];
$client = new Client('https://example.test/proxy/', 'secret', function ($method, $url, $headers, $body) use (&$requests, &$response) {
    $requests[] = [$method, $url, $headers, $body];
    return $response;
});
$job = $client->submit('hello', ['session_id' => 's1', 'config' => ['model' => 'x']], 'key-1');
check($job['job_id'] === 'run_1', 'submit response');
check($requests[0][0] === 'POST' && $requests[0][1] === 'https://example.test/proxy/api/v1/runs', 'submit URL');
check(in_array('Authorization: Bearer secret', $requests[0][2], true) && in_array('Idempotency-Key: key-1', $requests[0][2], true) && in_array('Content-Type: application/json', $requests[0][2], true), 'submit headers');
check(json_decode($requests[0][3], true, 512, JSON_THROW_ON_ERROR) === ['prompt' => 'hello', 'session_id' => 's1', 'config' => ['model' => 'x']], 'submit body');
$client->submit('empty', ['config' => [], 'recipe_config' => [], 'tags' => []]);
$emptyBody = json_decode($requests[1][3], false, 512, JSON_THROW_ON_ERROR);
check($emptyBody->config == (object) [] && $emptyBody->recipe_config == (object) [] && $emptyBody->tags === [], 'empty configuration objects and list');
$client->submit('nested', ['config' => ['items' => []], 'recipe_config' => ['steps' => []]]);
$nestedBody = json_decode($requests[2][3], false, 512, JSON_THROW_ON_ERROR);
check($nestedBody->config->items === [] && $nestedBody->recipe_config->steps === [], 'nested lists remain arrays');
$requests = array_slice($requests, 0, 1);
$response = [200, '{"jobs":[],"total":0,"page":2,"page_size":10}'];
$client->list('running', 'a b', 2, 10);
check($requests[1][1] === 'https://example.test/proxy/api/v1/runs?status=running&session_id=a%20b&page=2&page_size=10', 'list filters');
$response = [200, '{"status":"running"}'];
$client->status('a/b');
$client->result('a/b');
$client->cancel('a/b');
check($requests[2][0] === 'GET' && str_ends_with($requests[2][1], '/a%2Fb'), 'status path');
check($requests[3][0] === 'GET' && str_ends_with($requests[3][1], '/a%2Fb/result'), 'result path');
check($requests[4][0] === 'POST' && str_ends_with($requests[4][1], '/a%2Fb/cancel') && $requests[4][3] === null, 'cancel request');
$response = [409, '{"detail":"not complete"}'];
try { $client->result('run_1'); throw new RuntimeException('missing HTTP exception'); }
catch (ApiException $e) { check($e->statusCode === 409 && $e->responseBody === '{"detail":"not complete"}', 'HTTP error details'); }
$response = [200, 'not json'];
try { $client->status('run_1'); throw new RuntimeException('missing JSON exception'); }
catch (JsonException $e) { }
echo "Jobs client contract tests passed\n";
