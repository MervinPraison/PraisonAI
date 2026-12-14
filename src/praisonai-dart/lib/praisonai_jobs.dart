import 'dart:convert';
import 'dart:io';

/// An unsuccessful HTTP response from the Jobs API.
class JobsApiException implements Exception {
  JobsApiException(this.statusCode, this.body, this.headers);
  final int statusCode;
  final String body;
  final HttpHeaders headers;

  @override
  String toString() => 'JobsApiException ($statusCode): $body';
}

/// Client for the server's JSON Jobs endpoints. Close it when finished.
class JobsClient {
  JobsClient(String baseUrl, {this.apiKey, HttpClient? httpClient})
      : _base = Uri.parse(baseUrl),
        _http = httpClient ?? HttpClient() {
    if (!(_base.scheme == 'http' || _base.scheme == 'https') ||
        _base.host.isEmpty || _base.hasQuery || _base.hasFragment) {
      throw ArgumentError.value(baseUrl, 'baseUrl', 'Expected an HTTP URL without query or fragment');
    }
  }

  final Uri _base;
  final String? apiKey;
  final HttpClient _http;

  Uri _url(List<String> suffix, [Map<String, String>? query]) {
    final prefix = _base.pathSegments.where((s) => s.isNotEmpty);
    return _base.replace(pathSegments: [...prefix, 'api', 'v1', 'runs', ...suffix], queryParameters: query);
  }

  Future<Map<String, dynamic>> _request(String method, List<String> path,
      {Map<String, String>? query, Map<String, dynamic>? body, String? idempotencyKey}) async {
    final request = await _http.openUrl(method, _url(path, query));
    request.headers.set(HttpHeaders.acceptHeader, 'application/json');
    if (apiKey != null) request.headers.set(HttpHeaders.authorizationHeader, 'Bearer $apiKey');
    if (idempotencyKey != null) request.headers.set('Idempotency-Key', idempotencyKey);
    if (body != null) {
      request.headers.contentType = ContentType.json;
      request.write(jsonEncode(body));
    }
    final response = await request.close();
    final text = await utf8.decoder.bind(response).join();
    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw JobsApiException(response.statusCode, text, response.headers);
    }
    return (jsonDecode(text) as Map).cast<String, dynamic>();
  }

  /// Submit a request with the server's snake_case fields, including `prompt`.
  Future<Map<String, dynamic>> submit(Map<String, dynamic> request, {String? idempotencyKey}) =>
      _request('POST', [], body: request, idempotencyKey: idempotencyKey);

  Future<Map<String, dynamic>> list({String? status, String? sessionId, int? page, int? pageSize}) =>
      _request('GET', [], query: {
        if (status != null) 'status': status,
        if (sessionId != null) 'session_id': sessionId,
        if (page != null) 'page': '$page',
        if (pageSize != null) 'page_size': '$pageSize',
      });

  Future<Map<String, dynamic>> status(String jobId) => _request('GET', [jobId]);
  Future<Map<String, dynamic>> result(String jobId) => _request('GET', [jobId, 'result']);
  Future<Map<String, dynamic>> cancel(String jobId) => _request('POST', [jobId, 'cancel']);

  void close({bool force = false}) => _http.close(force: force);
}
