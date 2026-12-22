package com.newoether.agora.ui.chat.message

import androidx.compose.foundation.layout.size
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ButtonDefaults
import com.newoether.agora.ui.motion.MotionAwareCircularProgressIndicator as CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.res.stringResource
import com.newoether.agora.R
import com.newoether.agora.model.ChatMessage
import com.newoether.agora.model.Participant
import com.newoether.agora.data.CustomProviderConfig
import com.newoether.agora.data.modelDisplayName
import com.newoether.agora.ui.components.InfoDialog
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Read-only message metadata (timestamp + resolved model name) shown from the overflow menu. */
@Composable
internal fun MessageInfoDialog(
    message: ChatMessage,
    modelAliases: Map<String, String>,
    showProviderName: Boolean,
    customProviders: List<CustomProviderConfig> = emptyList(),
    onDismiss: () -> Unit
) {
    val sdf = remember { SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()) }
    val dateString = if (message.timestamp == 0L) stringResource(R.string.unknown)
        else sdf.format(Date(message.timestamp))
    val modelName = message.modelName
    val modelDisplay = if (modelName != null) {
        modelDisplayName(modelName, modelAliases, customProviders, showProviderName)
    } else stringResource(R.string.unknown)
    val tokenUsage = tokenUsagePresentation(message.tokenUsage)
    val localRun = remember(message.id) {
        com.newoether.agora.data.LocalRunStatsStore.get(message.id)
    }
    val inputTokens = when {
        tokenUsage.input == null -> "—"
        tokenUsage.cachedInput != null -> stringResource(
            R.string.token_count_with_cached,
            tokenUsage.input,
            tokenUsage.cachedInput,
        )
        else -> stringResource(R.string.token_count, tokenUsage.input)
    }
    val generationSpeed = tokenUsage.generationTokensPerSecond?.let {
        String.format(Locale.getDefault(), "~%.1f token/s", it)
    } ?: "—"
    val outputTokens = tokenUsage.output?.let {
        stringResource(R.string.token_count, it)
    } ?: "—"

    InfoDialog(
        title = stringResource(R.string.message_info),
        lines = buildList {
            add(stringResource(R.string.time_with_label, dateString))
            if (message.participant == Participant.MODEL) {
                add(stringResource(R.string.model_with_label, modelDisplay))
                add(stringResource(R.string.input_tokens_with_label, inputTokens))
                add(stringResource(R.string.output_tokens_with_label, outputTokens))
                add(stringResource(R.string.generation_speed_with_label, generationSpeed))
                localRun?.let { addAll(localRunLines(it)) }
            }
        },
        onDismiss = onDismiss,
    )
}

/** Specialized confirmation: Compact deletion reparents descendants and removes only the pill. */
@Composable
internal fun ContextCompactDeleteDialog(
    enabled: Boolean = true,
    pending: Boolean = false,
    scopeNote: String? = null,
    onConfirm: () -> Unit,
    onDismiss: () -> Unit,
) {
    AlertDialog(
        containerColor = MaterialTheme.colorScheme.surfaceContainer,
        onDismissRequest = { if (!pending) onDismiss() },
        properties = DialogProperties(
            dismissOnBackPress = !pending,
            dismissOnClickOutside = !pending,
        ),
        title = {
            Text(
                stringResource(R.string.delete_compact_message_title),
                fontWeight = FontWeight.Bold,
            )
        },
        text = { Text(stringResource(R.string.delete_compact_message_confirm) + scopeNote.suffix()) },
        confirmButton = {
            TextButton(
                onClick = onConfirm,
                enabled = enabled && !pending,
                colors = ButtonDefaults.textButtonColors(
                    contentColor = MaterialTheme.colorScheme.error,
                ),
            ) {
                if (pending) {
                    CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 3.dp)
                } else {
                    Text(stringResource(R.string.delete))
                }
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss, enabled = enabled && !pending) {
                Text(stringResource(R.string.cancel))
            }
        },
    )
}

/** Destructive confirmation for deleting a single message (and its subtree). */
@Composable
internal fun MessageDeleteDialog(
    deletesConversation: Boolean = false,
    enabled: Boolean = true,
    pending: Boolean = false,
    scopeNote: String? = null,
    onConfirm: () -> Unit,
    onDismiss: () -> Unit
) {
    AlertDialog(
        containerColor = MaterialTheme.colorScheme.surfaceContainer,
        onDismissRequest = { if (!pending) onDismiss() },
        properties = DialogProperties(
            dismissOnBackPress = !pending,
            dismissOnClickOutside = !pending,
        ),
        title = {
            Text(
                stringResource(
                    if (deletesConversation) R.string.delete_conversation_title
                    else R.string.delete_message_title,
                ),
                fontWeight = FontWeight.Bold,
            )
        },
        text = {
            Text(
                stringResource(
                    if (deletesConversation) R.string.delete_conversation_from_message_confirm
                    else R.string.delete_message_confirm,
                ) + scopeNote.suffix(),
            )
        },
        confirmButton = {
            TextButton(
                onClick = onConfirm,
                enabled = enabled && !pending,
                colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error)
            ) {
                if (pending) {
                    CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 3.dp)
                } else {
                    Text(stringResource(R.string.delete))
                }
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss, enabled = enabled && !pending) {
                Text(stringResource(R.string.cancel))
            }
        }
    )
}

private fun String?.suffix(): String = this?.let { "\n\n$it" }.orEmpty()

/** On-device run details for the info lines: prompt processing, time to first token, backend. */
@Composable
private fun localRunLines(run: com.newoether.agora.data.LocalRunStats): List<String> {
    val promptSpeed = run.promptTokensPerSecond?.let {
        String.format(Locale.getDefault(), "%.0f token/s", it)
    } ?: "—"
    val promptSeconds = String.format(Locale.getDefault(), "%.1f", run.promptMs / 1000.0)
    return buildList {
        add(stringResource(R.string.local_prompt_processing_with_label, run.promptProcessedTokens, promptSeconds, promptSpeed))
        run.firstTokenMs?.let { ms ->
            add(stringResource(R.string.local_first_token_with_label, String.format(Locale.getDefault(), "%.1f", ms / 1000.0)))
        }
        add(stringResource(R.string.local_backend_with_label, localBackendLabel(run.backend)))
        val draft = run.draft
        when {
            draft == null -> Unit
            draft.startsWith("off: ") ->
                add(stringResource(R.string.local_draft_off_with_label, draft.removePrefix("off: ")))
            else -> run.tokensPerDraftPass?.let { perPass ->
                add(stringResource(R.string.local_draft_with_label, draft,
                    String.format(Locale.getDefault(), "%.2f", perPass)))
            }
        }
    }
}

/** "GPUOpenCL" → "GPU (OpenCL)"; CPU reasons ("CPU: weights unsupported on GPU") pass through. */
internal fun localBackendLabel(backend: String): String = when {
    backend.startsWith("CPU") -> backend
    backend.startsWith("GPU") && backend.length > 3 -> "GPU (${backend.removePrefix("GPU")})"
    else -> backend
}
