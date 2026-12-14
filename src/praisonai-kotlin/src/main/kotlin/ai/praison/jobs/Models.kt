package ai.praison.jobs

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject

@Serializable
data class JobSubmitRequest(
    val prompt: String,
    @SerialName("agent_file") val agentFile: String? = null,
    @SerialName("agent_yaml") val agentYaml: String? = null,
    @SerialName("recipe_name") val recipeName: String? = null,
    @SerialName("recipe_config") val recipeConfig: JsonObject? = null,
    val framework: String? = null,
    val config: JsonObject? = null,
    @SerialName("webhook_url") val webhookUrl: String? = null,
    val timeout: Int? = null,
    @SerialName("session_id") val sessionId: String? = null,
    @SerialName("idempotency_key") val idempotencyKey: String? = null,
    @SerialName("idempotency_scope") val idempotencyScope: String? = null,
) {
    companion object {
        @JvmStatic
        fun builder(prompt: String): Builder = Builder(prompt)
    }

    class Builder internal constructor(private val prompt: String) {
        private var agentFile: String? = null
        private var agentYaml: String? = null
        private var recipeName: String? = null
        private var recipeConfig: JsonObject? = null
        private var framework: String? = null
        private var config: JsonObject? = null
        private var webhookUrl: String? = null
        private var timeout: Int? = null
        private var sessionId: String? = null
        private var idempotencyKey: String? = null
        private var idempotencyScope: String? = null

        fun agentFile(value: String) = apply { agentFile = value }
        fun agentYaml(value: String) = apply { agentYaml = value }
        fun recipeName(value: String) = apply { recipeName = value }
        fun recipeConfig(value: JsonObject) = apply { recipeConfig = value }
        fun framework(value: String) = apply { framework = value }
        fun config(value: JsonObject) = apply { config = value }
        fun webhookUrl(value: String) = apply { webhookUrl = value }
        fun timeout(value: Int) = apply { timeout = value }
        fun sessionId(value: String) = apply { sessionId = value }
        fun idempotencyKey(value: String) = apply { idempotencyKey = value }
        fun idempotencyScope(value: String) = apply { idempotencyScope = value }

        fun build(): JobSubmitRequest = JobSubmitRequest(
            prompt = prompt,
            agentFile = agentFile,
            agentYaml = agentYaml,
            recipeName = recipeName,
            recipeConfig = recipeConfig,
            framework = framework,
            config = config,
            webhookUrl = webhookUrl,
            timeout = timeout,
            sessionId = sessionId,
            idempotencyKey = idempotencyKey,
            idempotencyScope = idempotencyScope,
        )
    }
}

@Serializable
data class JobSubmission(
    @SerialName("job_id") val jobId: String,
    val status: String,
    @SerialName("created_at") val createdAt: String,
    @SerialName("poll_url") val pollUrl: String,
    @SerialName("stream_url") val streamUrl: String,
) {
    var location: String? = null
        internal set

    var retryAfter: String? = null
        internal set
}

@Serializable
data class JobProgress(
    val percentage: Double = 0.0,
    @SerialName("current_step") val currentStep: String? = null,
    @SerialName("steps_completed") val stepsCompleted: Int = 0,
    @SerialName("steps_total") val stepsTotal: Int? = null,
)

@Serializable
data class JobStatusResponse(
    @SerialName("job_id") val jobId: String,
    val status: String,
    val progress: JobProgress = JobProgress(),
    @SerialName("created_at") val createdAt: String,
    @SerialName("started_at") val startedAt: String? = null,
    @SerialName("completed_at") val completedAt: String? = null,
    @SerialName("agent_id") val agentId: String? = null,
    @SerialName("run_id") val runId: String? = null,
    @SerialName("session_id") val sessionId: String? = null,
    val error: String? = null,
    @SerialName("retry_after") val retryAfter: Int? = null,
)

@Serializable
data class JobResult(
    @SerialName("job_id") val jobId: String,
    val status: String,
    val result: JsonElement? = null,
    @SerialName("result_url") val resultUrl: String? = null,
    val metrics: JsonObject? = null,
    @SerialName("created_at") val createdAt: String,
    @SerialName("started_at") val startedAt: String? = null,
    @SerialName("completed_at") val completedAt: String? = null,
    @SerialName("duration_seconds") val durationSeconds: Double? = null,
    val error: String? = null,
)

@Serializable
data class JobPage(
    val jobs: List<JobStatusResponse>,
    val total: Long,
    val page: Int = 1,
    @SerialName("page_size") val pageSize: Int = 20,
)
