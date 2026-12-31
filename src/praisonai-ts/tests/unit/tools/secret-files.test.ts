import { isSecretFile } from '../../../src/tools/local/secret-files';

it.each([
  '.env', '.ENV', 'app/.env.local', '.env.production', 'prod.env', '.envrc', 'C:\\app\\.env', '.env::$DATA', '.env.',
  'server.pem', 'x:y.pem', 'tls/server.key', 'store.p12', 'id_rsa', '/home/a/.ssh/id_ed25519', '/home/a/.ssh/work', '/home/a/.aws/config',
  'credentials.json', '.aws/credentials', '.npmrc', '.netrc', '.git-credentials', '.docker/config.json', 'service-account-prod.json',
  'client_secret_1.json', 'secrets.yaml',
])('%s holds secrets', (file) => expect(isSecretFile(file)).toBe(true));

it.each([
  '', 'README.md', '.env.example', '.env.local.example', '.env.sample', 'src/env.ts', 'environment.md', 'src/credentials.ts', 'secrets.md',
  'id_rsa.pub', '/home/a/.ssh/known_hosts', 'config.json', 'key.md', 'package.json', '.env/lib/site.py', 'keys/readme.txt',
])('%s does not', (file) => expect(isSecretFile(file)).toBe(false));
