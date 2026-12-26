{{- define "praisonai-gateway.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "praisonai-gateway.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name (include "praisonai-gateway.name" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "praisonai-gateway.labels" -}}
app.kubernetes.io/name: {{ include "praisonai-gateway.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
{{- end -}}

{{- define "praisonai-gateway.selectorLabels" -}}
app.kubernetes.io/name: {{ include "praisonai-gateway.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "praisonai-gateway.serviceAccountName" -}}
{{- if .Values.serviceAccount.create -}}
{{- default (include "praisonai-gateway.fullname" .) .Values.serviceAccount.name -}}
{{- else -}}
{{- default "default" .Values.serviceAccount.name -}}
{{- end -}}
{{- end -}}

{{/* Name of the secret holding GATEWAY_AUTH_TOKEN (existing or chart-managed). */}}
{{- define "praisonai-gateway.authSecretName" -}}
{{- if .Values.auth.existingSecret -}}
{{- .Values.auth.existingSecret -}}
{{- else -}}
{{- printf "%s-auth" (include "praisonai-gateway.fullname" .) -}}
{{- end -}}
{{- end -}}

{{/*
Fail fast on broken/insecure auth configuration.
When auth is enabled the Deployment wires GATEWAY_AUTH_TOKEN from a Secret, so a
token source is always required — otherwise the pod would reference a Secret that
is never created (CreateContainerConfigError). Exposing via ingress makes this a
security issue too; the message below calls that out explicitly.
*/}}
{{- define "praisonai-gateway.validateAuth" -}}
{{- if .Values.auth.enabled -}}
{{- if and (not .Values.auth.existingSecret) (not .Values.auth.token) -}}
{{- if .Values.ingress.enabled -}}
{{- fail "auth.enabled and ingress.enabled are true but no auth.existingSecret or auth.token was provided. Refusing to expose the gateway without a GATEWAY_AUTH_TOKEN." -}}
{{- else -}}
{{- fail "auth.enabled is true but no auth.existingSecret or auth.token was provided. Set one of them, or disable auth with auth.enabled=false." -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/* Name of the claim holding the gateway's state (existing or chart-managed). */}}
{{- define "praisonai-gateway.stateClaimName" -}}
{{- if .Values.persistence.existingClaim -}}
{{- .Values.persistence.existingClaim -}}
{{- else -}}
{{- printf "%s-state" (include "praisonai-gateway.fullname" .) -}}
{{- end -}}
{{- end -}}

{{/*
One state folder belongs to one gateway process, so persistence excludes several
replicas. `default dict`: `helm upgrade --reuse-values` from an older chart has no
persistence values.
*/}}
{{- define "praisonai-gateway.validatePersistence" -}}
{{- if (.Values.persistence | default dict).enabled -}}
{{- if or .Values.autoscaling.enabled (gt (int .Values.replicaCount) 1) -}}
{{- fail "persistence.enabled needs a single gateway pod: one state folder belongs to one gateway process. Set replicaCount to 1 and autoscaling.enabled=false, or disable persistence." -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/*
Seconds a stopping pod gets: the given value, or enough for the drain of running
chats (config.gateway.drain_timeout) plus 15, and never less than 30.
*/}}
{{- define "praisonai-gateway.terminationGracePeriodSeconds" -}}
{{- if or (kindIs "invalid" .Values.terminationGracePeriodSeconds) (eq (toString .Values.terminationGracePeriodSeconds) "") -}}
{{- $gateway := (.Values.config | default dict).gateway | default dict -}}
{{- $drain := $gateway.drain_timeout | default 0 | float64 | ceil | int64 -}}
{{- max 30 (add $drain 15) -}}
{{- else -}}
{{- .Values.terminationGracePeriodSeconds -}}
{{- end -}}
{{- end -}}
