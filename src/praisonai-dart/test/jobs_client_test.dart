import 'dart:convert';
import 'dart:io';

import '../lib/praisonai_jobs.dart';

void check(bool condition, String message) {
  if (!condition) throw StateError(message);
}

Future<void> main() async {
  final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
  final seen = <String>[];
  final serving = server.forEach((request) async {
    final uri = request.uri;
    seen.add('${request.method} ${uri.path}');
    check(request.headers.value('authorization') == 'Bearer secret', 'authorization');
    if (request.method == 'POST' && uri.path.endsWith('/runs')) {
      check(request.headers.value('idempotency-key') == 'same-key', 'idempotency');
      final body = jsonDecode(await utf8.decoder.bind(request).join()) as Map;
      check(body['prompt'] == 'hello' && body['agent_yaml'] == 'agent', 'submit body');
      request.response.statusCode = 202;
      request.response.write('{"job_id":"run 1","status":"queued"}');
    } else if (uri.path.endsWith('/result')) {
      request.response.statusCode = 409;
      request.response.headers.set('Retry-After', '2');
      request.response.write('{"detail":"not complete"}');
    } else if (uri.path.endsWith('/runs')) {
      check(uri.queryParameters['session_id'] == 'a & b', 'query encoding');
      check(uri.queryParameters['page_size'] == '10', 'pagination');
      request.response.write('{"jobs":[],"total":0,"page":1,"page_size":10}');
    } else {
      request.response.write('{"job_id":"run 1","status":"running"}');
    }
    await request.response.close();
  });
  final client = JobsClient('http://127.0.0.1:${server.port}/proxy/', apiKey: 'secret');
  try {
    final submitted = await client.submit({'prompt': 'hello', 'agent_yaml': 'agent'}, idempotencyKey: 'same-key');
    check(submitted['job_id'] == 'run 1', 'submit response');
    await client.list(sessionId: 'a & b', page: 1, pageSize: 10);
    await client.status('run 1');
    await client.cancel('run 1');
    try {
      await client.result('run 1');
      throw StateError('expected error');
    } on JobsApiException catch (e) {
      check(e.statusCode == 409 && e.body.contains('not complete'), 'error response');
      check(e.headers.value('retry-after') == '2', 'retry header');
    }
    check(seen.join('|') == 'POST /proxy/api/v1/runs|GET /proxy/api/v1/runs|GET /proxy/api/v1/runs/run%201|POST /proxy/api/v1/runs/run%201/cancel|GET /proxy/api/v1/runs/run%201/result', 'routes: $seen');
  } finally {
    client.close();
    await server.close(force: true);
    await serving;
  }
  print('Jobs client tests passed');
}
