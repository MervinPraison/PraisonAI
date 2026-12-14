# PraisonAI Jobs client for Dart

Requires Dart 3 and a running PraisonAI Jobs HTTP server. This package uses
`dart:io`, so it supports Dart VM applications, not browser builds. It has no
package dependencies.

```dart
import 'package:praisonai_jobs/praisonai_jobs.dart';

Future<void> main() async {
  final jobs = JobsClient('http://127.0.0.1:8005', apiKey: 'your-key');
  try {
    final submitted = await jobs.submit(
      {'prompt': 'Summarize this topic', 'session_id': 'session-1'},
      idempotencyKey: 'request-123',
    );
    final id = submitted['job_id'] as String;
    final status = await jobs.status(id);
    print(await jobs.list(sessionId: 'session-1', page: 1, pageSize: 20));
    // Call result after reaching a terminal state, or cancel while active.
    if (const {'succeeded', 'failed', 'cancelled'}.contains(status['status'])) {
      print(await jobs.result(id));
    }
  } on JobsApiException catch (error) {
    print('${error.statusCode}: ${error.body}');
  } finally {
    jobs.close();
  }
}
```

The base URL may include a reverse-proxy path prefix. The optional API key is
sent as a Bearer token. Submit accepts the server's JSON fields (such as
`agent_file`, `agent_yaml`, `recipe_name`, `config`, `timeout`, and
`webhook_url`); responses are JSON maps retaining all server fields. The
idempotency header takes precedence over the request body key on the server.
Non-2xx responses throw `JobsApiException` with status, raw body and headers,
including `Retry-After` when supplied. Network and JSON decoding errors
propagate. The client does not retry requests or poll automatically.

Run offline tests with `dart run test/jobs_client_test.dart`.
