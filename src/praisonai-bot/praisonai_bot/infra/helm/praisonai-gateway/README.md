# praisonai-gateway Helm chart

Minimal, production-oriented Helm chart for the PraisonAI **gateway** (WebSocket +
REST) service. It reuses the official GHCR image — no new build pipeline is required.

## Quick start

```bash
# 1. Create the secrets: gateway auth, bot token from @BotFather, model key
kubectl create secret generic praisonai-gateway-auth \
  --from-literal=GATEWAY_AUTH_TOKEN="$(openssl rand -hex 16)"
kubectl create secret generic praisonai-telegram \
  --from-literal=TELEGRAM_BOT_TOKEN="<your bot token>"
kubectl create secret generic praisonai-llm \
  --from-literal=OPENAI_API_KEY="<your key>"

# 2. Write values.yaml: the gateway does not start without a config
cat > values.yaml <<'EOF'
config:
  agents:
    assistant:
      instructions: You are a helpful assistant.
  channels:
    telegram:
      token: ${TELEGRAM_BOT_TOKEN}
      allowed_users: ["123456789"]
  gateway:
    allowed_origins: ["https://agents.example.com"]
env:
  - name: TELEGRAM_BOT_TOKEN
    valueFrom:
      secretKeyRef: { name: praisonai-telegram, key: TELEGRAM_BOT_TOKEN }
  - name: OPENAI_API_KEY
    valueFrom:
      secretKeyRef: { name: praisonai-llm, key: OPENAI_API_KEY }
EOF

# 3. Install from a local checkout
helm install praisonai ./src/praisonai-bot/praisonai_bot/infra/helm/praisonai-gateway \
  -f values.yaml \
  --set auth.existingSecret=praisonai-gateway-auth \
  --set image.tag=latest
```

The image can run the Telegram channel as it is. For Slack or Discord, build an
image on top of it with `RUN pip install "praisonai-bot[bot]"` and set
`image.repository`.

Port-forward to test:

```bash
kubectl port-forward svc/praisonai-praisonai-gateway 8765:8765
curl http://127.0.0.1:8765/health
```

## Configuration

| Key | Default | Description |
|-----|---------|-------------|
| `replicaCount` | `1` | Gateway replicas. See WebSocket note below before scaling. |
| `image.repository` | `ghcr.io/mervinpraison/praisonai` | Official GHCR image. |
| `image.tag` | `""` (Chart `appVersion`) | Pin a released tag in production. |
| `config` | `{}` | Contents of `gateway.yaml`, mounted from a ConfigMap. Required unless the image contains a config. Keep secrets in `env` as `${NAME}`. |
| `command` | `["praisonai","gateway","start","--host","0.0.0.0"]` | Container entrypoint. |
| `auth.enabled` | `true` | Inject `GATEWAY_AUTH_TOKEN` into the pod. |
| `auth.existingSecret` | `""` | Reference a pre-created Secret (preferred / GitOps-friendly). |
| `auth.token` | `""` | Inline token; chart creates a Secret. Avoid in Git. |
| `service.port` | `8765` | Gateway listen port (`GATEWAY_PORT`). |
| `ingress.enabled` | `false` | Expose via Ingress with WebSocket annotations. |
| `probes.path` | `/health` | Liveness/readiness probe path. |
| `autoscaling.enabled` | `false` | Optional CPU-based HPA. |
| `persistence.enabled` | `false` | Keep the gateway's state on a volume. Needs a single replica. |
| `persistence.existingClaim` | `""` | Use this claim instead of creating `<fullname>-state`. |
| `persistence.storageClass` | `""` (cluster default) | StorageClass of the created claim. |
| `persistence.accessModes` | `[ReadWriteOnce]` | Access modes of the created claim. |
| `persistence.size` | `1Gi` | Size of the created claim. |
| `persistence.mountPath` | `/root/.praisonai` | `~/.praisonai` of the user in the container. |
| `terminationGracePeriodSeconds` | `null` | Time to stop before Kubernetes kills the pod. `null` is 30, or `config.gateway.drain_timeout` plus 15 if that is more. |

See [`values.yaml`](./values.yaml) for the full list, including `env` (e.g.
`OPENAI_API_KEY` via `secretKeyRef`), ingress hosts/TLS, resources, and scheduling.

## Security

When `auth.enabled=true` (the default) the chart **refuses to render** unless a
token source (`auth.existingSecret` or `auth.token`) is provided — otherwise the
pod would reference a Secret that is never created. If the gateway is additionally
exposed via `ingress.enabled=true`, the failure message calls out the security
risk explicitly, so you cannot accidentally expose an unauthenticated gateway.

To run without a token (e.g. local testing behind trusted networking) set
`auth.enabled=false`.

## Keep conversations when a pod is replaced

The gateway keeps sessions, the message journal, the outbound queue and pairings
in `~/.praisonai`. By default that folder is lost with the pod. Put it on a volume:

```yaml
persistence:
  enabled: true
```

A replacement pod then continues the conversations, resumes interrupted turns
where it can and sends again the replies that a channel could not deliver. Telegram
is the exception: it does not keep a reply that failed after all its retries. A
WebSocket client gets its session and transcript back, but the agent does not see
the earlier messages of that session.

- This gives restart on another node, if the storage can move there. It does not
  give several active replicas: the chart refuses to render with `replicaCount`
  above 1 or `autoscaling.enabled`, and an upgrade stops the old pod before it
  starts the new one, so the gateway is away for that time.
- After `kubectl delete pod` or an eviction, Kubernetes may start the new pod while
  the old one still stops. `ReadWriteOnce` keeps out other nodes, not a second pod on
  the same node. Two gateways on one state folder can send replies twice and mark
  running work as lost. If your storage supports it, set `persistence.accessModes` to
  `[ReadWriteOncePod]` so that the new pod waits. Choose this before you first enable
  persistence: a claim's access modes cannot change.
- The official image runs as root. For another user, set `persistence.mountPath`
  to the `.praisonai` folder in that user's home, and `podSecurityContext.fsGroup`
  so that the user can write to the volume.
- The volume also holds pairings and the secrets that sign them, so restrict who can
  read it. `helm uninstall` leaves the created claim in place. To delete all of it,
  delete the claim `<fullname>-state` yourself.
- All gateway state (locks, queues, pairing, home channels) lives under
  `PRAISONAI_HOME` when set (else `~/.praisonai`). If you set `PRAISONAI_HOME`
  in `env`, set `persistence.mountPath` to the same directory so state stays on
  the volume.
- To turn this on for a release of an older chart, use `--reset-then-reuse-values`
  or `-f values.yaml`. `--reuse-values` does not load the new defaults.
- To turn this on for a release that Helm 4 installed, add `--server-side=false` to
  that one `helm upgrade`. Without it Kubernetes refuses the change of strategy:
  `spec.strategy.rollingUpdate: Forbidden`.
- If `config.gateway.drain_timeout` is a `${NAME}`, or `command` has
  `--drain-timeout`, the chart cannot read it: set `terminationGracePeriodSeconds`.

## WebSocket ingress

The gateway is stateful per connection. The default NGINX annotations set long
read/send timeouts. For multiple replicas, set `config.gateway.turn_lock` to
`{ backend: redis, url: "${REDIS_URL}" }` so two pods never run one session at the
same time, and enable **sticky sessions**, because each pod keeps its own sessions:

```yaml
ingress:
  annotations:
    nginx.ingress.kubernetes.io/proxy-read-timeout: "3600"
    nginx.ingress.kubernetes.io/proxy-send-timeout: "3600"
    nginx.ingress.kubernetes.io/affinity: "cookie"
```

## Scope

This chart intentionally covers the **gateway** only. Other services (serve, claw,
bots) run from their own GHCR images and can be templated similarly if needed.
