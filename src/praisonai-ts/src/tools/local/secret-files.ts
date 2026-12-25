/** Which files hold secrets by their name: the one list for the file tools, a knowledge folder and instruction files. */

const NAMES = new Set([
  '.envrc', '.netrc', '_netrc', '.npmrc', '.yarnrc.yml', '.pypirc', '.pgpass', '.my.cnf', '.htpasswd', '.git-credentials',
  '.dockercfg', '.modal.toml', '.vault-token', 'credentials', '.credentials', 'credentials.json', '.credentials.json', 'credentials.toml',
  'application_default_credentials.json', 'kubeconfig',
]);

const PATTERNS = [
  /^\.env(?:[._-](?!.*(?:example|sample|template|dist|defaults)$).*)?$/, // .env, .env.local, not .env.example
  /\.env$/, // prod.env
  /\.(?:pem|key|p12|pfx|p8|jks|keystore|ppk|kdbx|tfvars|tfstate)$/,
  /^id_(?:rsa|dsa|ecdsa|ed25519)(?:_sk)?$/,
  /^(?:client_secrets?|service[_-]?account).*\.json$/,
  /^\.?secrets?\.(?:json|ya?ml|toml|txt)$/,
];

/** Folders where every file counts, except those named in `PUBLIC`. */
const FOLDERS = /(?:^|\/)(?:\.ssh|\.gnupg|\.aws|\.azure|\.config\/gcloud)\/|(?:^|\/)(?:\.docker\/config\.json|\.kube\/config)$/;
const PUBLIC = /\.pub$|^(?:known_hosts|authorized_keys)(?:\.old)?$/;

/** Is this a `.env` file, a private key or a file of credentials? Told by the path alone; the file need not exist. */
export function isSecretFile(path: string): boolean {
  const whole = path.replace(/\\/g, '/').toLowerCase(); // case does not matter on macOS and Windows
  const name = whole.slice(whole.lastIndexOf('/') + 1);
  // Windows opens the same file for `.env.` and `.env::$DATA`.
  const names = [name, name.replace(/:.*$/, '').replace(/[. ]+$/, '')];
  return names.some((one) => NAMES.has(one) || PATTERNS.some((pattern) => pattern.test(one)))
    || (FOLDERS.test(whole) && !PUBLIC.test(name));
}
