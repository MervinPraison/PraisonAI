/** True for http://localhost, 127.0.0.0/8 and ::1 — the only safe plaintext hosts. */
export function isLoopbackEndpoint(url: string): boolean {
  let host: string;
  try {
    host = new URL(url).hostname.toLowerCase().replace(/^\[|\]$/g, '');
  } catch {
    return false;
  }
  return host === 'localhost' || host === '::1' || /^127\.\d+\.\d+\.\d+$/.test(host);
}

/** Why traces must not go to `url`, or `undefined`. Keys and prompts are not sent in the clear to another computer. */
export function refusedEndpoint(url: string): string | undefined {
  if (!/^https?:\/\/[^/]/i.test(url)) return 'only http(s) URLs are supported';
  if (/^https:/i.test(url) || isLoopbackEndpoint(url)) return undefined;
  return 'traces must not be sent over plaintext http to a non-local host; use https';
}
