import { createHmac } from 'crypto';
import { verifySlackSignature } from '../../../src/integrations/slack';

const secret = 'signing-secret';
const body = '{"type":"event_callback"}';
const now = () => Math.floor(Date.now() / 1000);
const sign = (timestamp: string | number, key = secret) =>
  `v0=${createHmac('sha256', key).update(`v0:${timestamp}:${body}`).digest('hex')}`;

describe('verifySlackSignature', () => {
  it.each([0, -240, 240])('accepts a current request (%i s off)', (offset) => {
    const ts = String(now() + offset);
    expect(verifySlackSignature(secret, sign(ts), ts, body)).toBe(true);
  });

  it.each([-3600, 3600])('refuses a correctly signed request %i s off', (offset) => {
    const ts = String(now() + offset);
    expect(verifySlackSignature(secret, sign(ts), ts, body)).toBe(false);
  });

  it('returns false instead of throwing on malformed values', () => {
    const ts = String(now());
    expect(verifySlackSignature(secret, sign(ts, 'other'), ts, body)).toBe(false);
    expect(verifySlackSignature(secret, 'v0=short', ts, body)).toBe(false);
    expect(verifySlackSignature(secret, undefined as any, ts, body)).toBe(false);
    expect(verifySlackSignature(secret, sign('soon'), 'soon', body)).toBe(false);
    expect(verifySlackSignature(secret, sign('undefined'), undefined as any, body)).toBe(false);
    expect(verifySlackSignature('', sign(ts, ''), ts, body)).toBe(false);
  });
});
