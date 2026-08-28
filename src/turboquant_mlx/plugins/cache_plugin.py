import json
import math
import re
import threading
import uuid
import mlx.core as mx

class TurboQuantKVCache:
    """
    KVCache реализация для Apple MLX.
    Заменяет стандартный mlx_lm.models.cache.KVCache на нашу сжатую версию TurboQuant.
    Она сжимает ключи (и значения по желанию) во время префил-фазы генерации.
    Поддерживает lazy initialization — компрессоры создаются при первом вызове update_and_fetch,
    что обеспечивает совместимость с Qwen/GQA-моделями (они вызывают KVCache() без аргументов).
    """
    step = 256  # для совместимости с mlx_lm server

    def __init__(self, head_dim: int = 0, n_kv_heads: int = 0, k_theta_bits: int = 8, k_radius_bits: int = 8, v_theta_bits: int = 3, v_radius_bits: int = 8, fp16_sink_size: int = 128, is_boundary: bool = False):
        self.head_dim = head_dim
        self.n_kv_heads = n_kv_heads
        
        self.offset = 0
        self.chunk_size = 64
        
        self.k_theta_bits = k_theta_bits
        self.k_radius_bits = k_radius_bits
        self.v_theta_bits = v_theta_bits
        self.v_radius_bits = v_radius_bits
        self.fp16_sink_size_default = fp16_sink_size
        self.is_boundary = is_boundary
        
        # Отложенная инициализация — компрессор создаётся при первом вызове update_and_fetch
        self._initialized = False
        self.compress_k = False
        self.compress_v = False
        self.fp16_sink_size = float('inf')  # По умолчанию не сжимаем до инициализации
        
        # Буфер для первых важных токенов без сжатия (Attention Sink) или для boundary-слоев
        self.sink_keys = None
        self.sink_values = None
        
        self.compressed_keys_chunks = []
        self.compressed_values_chunks = []
        
        self.uncompressed_keys_chunks = []
        self.uncompressed_values_chunks = []
        
        self.key_buffer = None
        self.value_buffer = None
        
        # Атрибуты для совместимости с mlx_lm server
        self.keys = None
        self.values = None

    def _lazy_init(self, head_dim: int, n_kv_heads: int):
        """Инициализирует компрессоры на основе реальной размерности тензора."""
        if self._initialized:
            return
        self.head_dim = head_dim
        self.n_kv_heads = n_kv_heads
        
        if self.is_boundary or (self.k_theta_bits >= 16 and self.v_theta_bits >= 16):
            self.fp16_sink_size = float('inf')
            self.compress_k = False
            self.compress_v = False
        else:
            self.fp16_sink_size = self.fp16_sink_size_default
            self.compress_k = self.k_theta_bits < 16
            self.compress_v = self.v_theta_bits < 16
            
            from turboquant_mlx.polarquant import PolarQuantCompressor
            if self.compress_k:
                self.k_compressor = PolarQuantCompressor(
                    feature_dim=head_dim, 
                    theta_bits=self.k_theta_bits, 
                    radius_bits=self.k_radius_bits
                )
            if self.compress_v:
                self.v_compressor = PolarQuantCompressor(
                    feature_dim=head_dim, 
                    theta_bits=self.v_theta_bits, 
                    radius_bits=self.v_radius_bits
                )
        
        self._initialized = True

    def _compress_and_store(self, k: mx.array, v: mx.array):
        b, h, s, d = k.shape
        
        if self.compress_k:
            k_2d = mx.reshape(k, (-1, d))
            compressed_k = self.k_compressor.compress(k_2d)
            self.compressed_keys_chunks.append((compressed_k, (b, h, s, d)))
        else:
            self.uncompressed_keys_chunks.append(k)
            
        if self.compress_v:
            v_2d = mx.reshape(v, (-1, d))
            compressed_v = self.v_compressor.compress(v_2d)
            self.compressed_values_chunks.append((compressed_v, (b, h, s, d)))
        else:
            self.uncompressed_values_chunks.append(v)

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        # Lazy init: определяем размерности из реального тензора
        b, h, s, d = keys.shape
        self._lazy_init(head_dim=d, n_kv_heads=h)
        
        prev_offset = self.offset
        self.offset += s
        
        # 1. Логика Attention Sink (или Boundary Layers) — slice indices must be int
        if not math.isfinite(self.fp16_sink_size):
            remaining_sink = s
        elif prev_offset < self.fp16_sink_size:
            remaining_sink = int(min(max(self.fp16_sink_size - prev_offset, 0), s))
        else:
            remaining_sink = 0

        if remaining_sink > 0:
            k_sink_part = keys[:, :, :remaining_sink, :]
            v_sink_part = values[:, :, :remaining_sink, :]
            
            if self.sink_keys is None:
                self.sink_keys = k_sink_part
                self.sink_values = v_sink_part
            else:
                self.sink_keys = mx.concatenate([self.sink_keys, k_sink_part], axis=2)
                self.sink_values = mx.concatenate([self.sink_values, v_sink_part], axis=2)
                
            k_compress_part = keys[:, :, remaining_sink:, :]
            v_compress_part = values[:, :, remaining_sink:, :]
        else:
            k_compress_part = keys
            v_compress_part = values
            
        # 2. Логика сжатия для оставшихся
        if k_compress_part.shape[2] > 0:
            if self.key_buffer is None:
                self.key_buffer = k_compress_part
                self.value_buffer = v_compress_part
            else:
                self.key_buffer = mx.concatenate([self.key_buffer, k_compress_part], axis=2)
                self.value_buffer = mx.concatenate([self.value_buffer, v_compress_part], axis=2)
                
            while self.key_buffer is not None and self.key_buffer.shape[2] >= self.chunk_size:
                chunk_k = self.key_buffer[:, :, :self.chunk_size, :]
                chunk_v = self.value_buffer[:, :, :self.chunk_size, :]
                
                self._compress_and_store(chunk_k, chunk_v)
                
                if self.key_buffer.shape[2] > self.chunk_size:
                    self.key_buffer = self.key_buffer[:, :, self.chunk_size:, :]
                    self.value_buffer = self.value_buffer[:, :, self.chunk_size:, :]
                else:
                    self.key_buffer = None
                    self.value_buffer = None
                
        # 3. Декомпрессия старых чанков в единый кэш
        full_keys = []
        full_values = []
        
        if self.sink_keys is not None:
            full_keys.append(self.sink_keys)
            full_values.append(self.sink_values)
            
        # Восстанавливаем k
        k_chunk_idx = 0
        comp_k_idx = 0
        uncomp_k_idx = 0
        while comp_k_idx < len(self.compressed_keys_chunks) or uncomp_k_idx < len(self.uncompressed_keys_chunks):
            if self.compress_k:
                comp_k, shape = self.compressed_keys_chunks[comp_k_idx]
                k_approx_2d = self.k_compressor.decompress(comp_k)
                full_keys.append(mx.reshape(k_approx_2d, shape))
                comp_k_idx += 1
            else:
                full_keys.append(self.uncompressed_keys_chunks[uncomp_k_idx])
                uncomp_k_idx += 1
                
        # Восстанавливаем v
        comp_v_idx = 0
        uncomp_v_idx = 0
        while comp_v_idx < len(self.compressed_values_chunks) or uncomp_v_idx < len(self.uncompressed_values_chunks):
            if self.compress_v:
                comp_v, shape = self.compressed_values_chunks[comp_v_idx]
                v_approx_2d = self.v_compressor.decompress(comp_v)
                full_values.append(mx.reshape(v_approx_2d, shape))
                comp_v_idx += 1
            else:
                full_values.append(self.uncompressed_values_chunks[uncomp_v_idx])
                uncomp_v_idx += 1
            
        if self.key_buffer is not None:
            full_keys.append(self.key_buffer)
            full_values.append(self.value_buffer)
            
        if not full_keys:
            return keys, values
            
        return mx.concatenate(full_keys, axis=2), mx.concatenate(full_values, axis=2)

    @property
    def state(self):
        k = []
        v = []
        if self.sink_keys is not None:
            k.append(self.sink_keys)
            v.append(self.sink_values)
            
        if self.compress_k:
            for comp_k, shape in self.compressed_keys_chunks:
                k.append(mx.reshape(self.k_compressor.decompress(comp_k), shape))
        else:
            for uncomp_k in self.uncompressed_keys_chunks:
                k.append(uncomp_k)
                
        if self.compress_v:
            for comp_v, shape in self.compressed_values_chunks:
                v.append(mx.reshape(self.v_compressor.decompress(comp_v), shape))
        else:
            for uncomp_v in self.uncompressed_values_chunks:
                v.append(uncomp_v)
                
        if self.key_buffer is not None:
            k.append(self.key_buffer)
            v.append(self.value_buffer)
            
        ret_k = mx.concatenate(k, axis=2) if k else mx.array([])
        ret_v = mx.concatenate(v, axis=2) if v else mx.array([])
        return ret_k, ret_v

    @state.setter
    def state(self, v):
        self.keys, self.values = v
        if self.keys is not None and hasattr(self.keys, "shape") and len(self.keys.shape) >= 3 and self.keys.size > 0:
            self.offset = int(self.keys.shape[2])
            self.sink_keys = self.keys
            self.sink_values = self.values
            self.compressed_keys_chunks = []
            self.compressed_values_chunks = []
            self.uncompressed_keys_chunks = []
            self.uncompressed_values_chunks = []
            self.key_buffer = None
            self.value_buffer = None
        else:
            self.offset = 0

    @property
    def meta_state(self):
        return ""

    @meta_state.setter
    def meta_state(self, v):
        if v is not None and v:
            raise ValueError("This cache has no meta_state but a meta_state was set.")

    def size(self):
        return self.offset

    def empty(self):
        return self.offset == 0 and self.sink_keys is None and self.key_buffer is None

    @property
    def nbytes(self):
        return self.memory_size

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        return n

    def make_mask(self, *args, **kwargs):
        from mlx_lm.models.cache import create_attention_mask
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    @classmethod
    def merge(cls, caches):
        from mlx_lm.models.cache import BatchKVCache
        return BatchKVCache.merge(caches)
        
    @property
    def memory_size(self):
        total_bytes = 0
        for t in [self.sink_keys, self.sink_values, self.key_buffer, self.value_buffer] + self.uncompressed_keys_chunks + self.uncompressed_values_chunks:
            if t is not None:
                total_bytes += t.size * 2
                
        for comp, _ in self.compressed_keys_chunks:
            total_bytes += sum(a.size * a.dtype.size for a in comp["angles"])
            if isinstance(comp.get("q_radius"), mx.array):
                total_bytes += comp["q_radius"].size * comp["q_radius"].dtype.size
                
        for comp, _ in self.compressed_values_chunks:
            total_bytes += sum(a.size * a.dtype.size for a in comp["angles"])
            if isinstance(comp.get("q_radius"), mx.array):
                total_bytes += comp["q_radius"].size * comp["q_radius"].dtype.size
            
        return total_bytes

_MISTRAL_REPO_MARKERS = ("mistral", "devstral", "mixtral")


def _is_mistral_repo(path_or_hf_repo) -> bool:
    lowered = str(path_or_hf_repo or "").lower()
    return any(marker in lowered for marker in _MISTRAL_REPO_MARKERS)


def _prepare_tokenizer_config(path_or_hf_repo, tokenizer_config):
    """Tokenizer kwargs for mlx_lm.load.

    Non-Mistral local models get ``fix_mistral_regex=False`` to silence
    Transformers' false-positive warning. Real Mistral/Devstral tokenizers
    need the regex fix, and mlx-lm only infers the Mistral tool parser when
    ``chat_template`` is a string — Transformers 5 can leave it as a dict,
    so we pin ``tool_parser_type`` for those repos.
    """
    tokenizer_config = dict(tokenizer_config or {})
    if _is_mistral_repo(path_or_hf_repo):
        tokenizer_config.setdefault("fix_mistral_regex", True)
        tokenizer_config.setdefault("tool_parser_type", "mistral")
    else:
        tokenizer_config.setdefault("fix_mistral_regex", False)
    return tokenizer_config


def _tool_schema_names(tools):
    names = []
    if not tools:
        return names
    for tool in tools:
        if isinstance(tool, str):
            names.append(tool)
            continue
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _resolve_mistral_tool_name(captured, tools):
    """Restore hyphenated names truncated by ``\\w+`` (e.g. reviewer → github-code-reviewer)."""
    if not captured:
        return captured
    names = _tool_schema_names(tools)
    if not names or captured in names:
        return captured
    matches = [
        name
        for name in names
        if name == captured or name.endswith(f"-{captured}") or name.endswith(f"__{captured}")
    ]
    if not matches:
        return captured
    return max(matches, key=len)


_MISTRAL_TOOL_CALL_RE = re.compile(
    r"\s*([A-Za-z0-9_-]+)(?:\[ARGS\])?\s*(\{.*\})\s*",
    re.DOTALL,
)
_MISTRAL_TOOL_PREFIX_RE = re.compile(
    r"^\s*[A-Za-z0-9_-]+(?:\[A(?:R(?:G(?:S)?)?)?\s*$|\[ARGS\]\s*\{?|\s*\{)",
)
_MISTRAL_TOOL_NAME_ONLY_RE = re.compile(r"^\s*[A-Za-z0-9_-]+\s*$")
_KEEPALIVE_INTERVAL_S = 15
_SSE_EMPTY_DELTA = b'data: {"choices":[{"index":0,"delta":{},"finish_reason":null}]}\n\n'
_mistral_tool_tls = threading.local()


def _parse_mistral_tool_text(text, tools=None):
    """Parse a standalone Mistral ``name[ARGS]{json}`` / ``name{json}`` blob.

    Returns a list of ``{"name", "arguments"}`` dicts, or None.
    """
    if not text or not isinstance(text, str):
        return None
    match = _MISTRAL_TOOL_CALL_RE.fullmatch(text.strip())
    if not match:
        return None
    raw_args = match.group(2)
    try:
        arguments = json.loads(raw_args)
    except json.JSONDecodeError:
        return None
    if not isinstance(arguments, dict):
        return None
    name = _resolve_mistral_tool_name(match.group(1), tools)
    return [{"name": name, "arguments": arguments}]


def _looks_like_mistral_tool_prefix(text) -> bool:
    if not text or not isinstance(text, str):
        return False
    stripped = text.strip()
    if not stripped:
        return False
    if _parse_mistral_tool_text(stripped):
        return True
    return bool(_MISTRAL_TOOL_PREFIX_RE.match(stripped) or _MISTRAL_TOOL_NAME_ONLY_RE.match(stripped))


def _format_openai_tool_call(parsed, streaming=False, index=0):
    call = {
        "function": {
            "name": parsed["name"],
            "arguments": json.dumps(parsed["arguments"], ensure_ascii=False),
        },
        "type": "function",
        "id": str(uuid.uuid4()),
    }
    if streaming:
        call["index"] = index
    return call


def _held_mistral_tool_text():
    return getattr(_mistral_tool_tls, "hold", "") or ""


def _set_held_mistral_tool_text(text):
    _mistral_tool_tls.hold = text or ""


def _reset_held_mistral_tool_text():
    _mistral_tool_tls.hold = ""


def _patch_mistral_tool_call_regex():
    """Accept Mistral tool calls when ``[ARGS]`` is a special token.

    mlx-lm's Mistral parser expects literal ``name[ARGS]{...}`` in detokenized
    text. Devstral encodes ``[ARGS]`` as a special token that the streaming
    detokenizer omits, leaving ``name{...}``. Stock ``\\w+`` also drops
    hyphens, so ``mcp-email-server__list_emails_metadata`` becomes
    ``server__list_emails_metadata``.
    """
    try:
        import regex as re
        import mlx_lm.tool_parsers.mistral as mistral_parser
    except ImportError:
        return

    if getattr(mistral_parser, "_turboquant_hyphen_names", False):
        return

    mistral_parser._tool_call_regex = re.compile(
        r"\s*([A-Za-z0-9_-]+)(?:\[ARGS\])?\s*(\{.*\})",
        re.DOTALL,
    )
    orig_parse = mistral_parser.parse_tool_call

    def parse_tool_call(text, tools=None):
        parsed = orig_parse(text, tools)
        if isinstance(parsed, dict) and "name" in parsed:
            parsed["name"] = _resolve_mistral_tool_name(parsed["name"], tools)
        return parsed

    mistral_parser.parse_tool_call = parse_tool_call
    mistral_parser._turboquant_args_optional = True
    mistral_parser._turboquant_hyphen_names = True
    print("[TurboQuant] Mistral tool parser keeps hyphenated names and optional [ARGS].")


def _patch_mistral_text_tool_promote():
    """Treat bare ``name[ARGS]{json}`` as a tool call, not assistant text.

    Devstral sometimes writes Mistral tool syntax in the normal text channel
    with ``finish_reason=stop``. OpenClaw's promoter does not understand that
    format, so rewrite it to OpenAI ``tool_calls`` and keep it out of content.
    This mlx-lm build classifies tokens with SequenceStateMachine (control
    tokens), so promotion happens in ``generate_response``.
    """
    try:
        import mlx_lm.server as server
    except ImportError:
        return

    if getattr(server.APIHandler.generate_response, "_turboquant_mistral_text_patched", False):
        return

    orig_generate_response = server.APIHandler.generate_response

    def generate_response(self, text, finish_reason, *args, tool_calls=None, **kwargs):
        if not _is_mistral_repo(getattr(self, "requested_model", "")):
            return orig_generate_response(
                self, text, finish_reason, *args, tool_calls=tool_calls, **kwargs
            )
        tool_calls = tool_calls or []
        incoming = text or ""
        if tool_calls:
            _reset_held_mistral_tool_text()
            return orig_generate_response(
                self, text, finish_reason, *args, tool_calls=tool_calls, **kwargs
            )

        acc = _held_mistral_tool_text() + incoming
        parsed = _parse_mistral_tool_text(acc)
        if finish_reason in ("stop", "length"):
            _reset_held_mistral_tool_text()
            if parsed:
                tool_calls = [
                    _format_openai_tool_call(call, streaming=self.stream, index=i)
                    for i, call in enumerate(parsed)
                ]
                text = ""
                if finish_reason == "stop":
                    finish_reason = "tool_calls"
            else:
                text = acc
            return orig_generate_response(
                self, text, finish_reason, *args, tool_calls=tool_calls, **kwargs
            )

        if parsed or _looks_like_mistral_tool_prefix(acc):
            _set_held_mistral_tool_text(acc)
            text = ""
        else:
            _reset_held_mistral_tool_text()
            text = acc if incoming != acc else incoming
        return orig_generate_response(
            self, text, finish_reason, *args, tool_calls=tool_calls, **kwargs
        )

    generate_response._turboquant_mistral_text_patched = True
    server.APIHandler.generate_response = generate_response
    print("[TurboQuant] Mistral name[ARGS]{json} text is promoted to tool_calls.")


def _message_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for fragment in content:
            if isinstance(fragment, dict):
                parts.append(fragment.get("text") or "")
            elif isinstance(fragment, str):
                parts.append(fragment)
        return "".join(parts)
    return str(content)


def _content_is_empty(content) -> bool:
    if content is None or content == "":
        return True
    if isinstance(content, list):
        if not content:
            return True
        return not any(
            (fragment.get("text") if isinstance(fragment, dict) else fragment)
            for fragment in content
        )
    return False


def _has_tool_calls(message) -> bool:
    tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
    return bool(tool_calls)


def _is_empty_assistant(message) -> bool:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return False
    return _content_is_empty(message.get("content")) and not _has_tool_calls(message)


def _sanitize_chat_messages(messages):
    """Drop empty assistants and merge consecutive same-role turns.

    Mistral/Devstral chat templates reject consecutive user or assistant roles
    and empty assistant content. OpenClaw retries after idle abort by appending
    a duplicate user message (and dropping the empty aborted assistant), which
    mlx-lm then 404s. Repair the transcript before apply_chat_template.
    """
    if not isinstance(messages, list):
        return messages

    kept = [dict(msg) for msg in messages if isinstance(msg, dict) and not _is_empty_assistant(msg)]
    if not kept:
        return kept

    merged = [kept[0]]
    changed = len(kept) != len(messages)
    for msg in kept[1:]:
        prev = merged[-1]
        role = msg.get("role")
        if role == prev.get("role") and role in ("user", "assistant", "system"):
            prev["content"] = "\n".join(
                part for part in (_message_text(prev.get("content")), _message_text(msg.get("content"))) if part
            )
            extra_calls = msg.get("tool_calls")
            if extra_calls:
                prev["tool_calls"] = list(prev.get("tool_calls") or []) + list(extra_calls)
            changed = True
            continue
        merged.append(msg)

    if changed:
        import logging
        logging.info(
            "Sanitized Mistral chat transcript: %s -> %s messages",
            len(messages),
            len(merged),
        )
    return merged


def _is_chat_template_error(exc) -> bool:
    module = type(exc).__module__ or ""
    name = type(exc).__name__
    if "jinja2" in module or name in (
        "TemplateError",
        "TemplateRuntimeError",
        "TemplateSyntaxError",
        "UndefinedError",
    ):
        return True
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "roles must alternate",
            "assistant message must have",
            "user message must have",
            "only user, assistant and tool",
            "conversation roles",
            "chat_template",
        )
    )


def _patch_mlx_lm_chat_template_compat():
    """Sanitize transcripts, keep SSE alive while queued, ignore disconnects."""
    import logging

    try:
        import mlx_lm.server as server
    except ImportError:
        return

    if getattr(server.ResponseGenerator.generate, "_turboquant_chat_compat_patched", False):
        return

    force_400 = threading.local()
    orig_generate = server.ResponseGenerator.generate
    orig_headers = server.APIHandler._set_completion_headers
    orig_stream_headers = server.APIHandler._set_stream_headers
    orig_end_headers = server.APIHandler.end_headers
    orig_handle = server.APIHandler.handle_completion

    class _LockedWriter:
        def __init__(self, wfile, lock):
            object.__setattr__(self, "_wfile", wfile)
            object.__setattr__(self, "_lock", lock)

        def write(self, data):
            with self._lock:
                return self._wfile.write(data)

        def flush(self):
            with self._lock:
                return self._wfile.flush()

        def __getattr__(self, name):
            return getattr(self._wfile, name)

    def _set_completion_headers(self, status_code, *args, **kwargs):
        if getattr(self, "_tq_stream_headers_sent", False):
            return
        if status_code == 404 and getattr(force_400, "value", False):
            status_code = 400
            force_400.value = False
        return orig_headers(self, status_code, *args, **kwargs)

    def _set_stream_headers(self, status_code=200, *args, **kwargs):
        if getattr(self, "_tq_stream_headers_sent", False):
            return
        return orig_stream_headers(self, status_code, *args, **kwargs)

    def end_headers(self):
        if getattr(self, "_tq_stream_headers_sent", False):
            return
        orig_end_headers(self)
        if getattr(self, "stream", False):
            self._tq_stream_headers_sent = True

    def generate(self, request, generation_args, progress_callback=None):
        if getattr(request, "request_type", None) == "chat" and request.messages is not None:
            request.messages = _sanitize_chat_messages(request.messages)
        try:
            return orig_generate(self, request, generation_args, progress_callback=progress_callback)
        except Exception as e:
            if _is_chat_template_error(e):
                force_400.value = True
            raise

    def handle_completion(self, request, stop_words):
        _reset_held_mistral_tool_text()
        stop_ka = threading.Event()
        write_lock = threading.Lock()
        orig_wfile = self.wfile
        ka_thread = None

        def send_stream_headers():
            if not getattr(self, "stream", False) or getattr(self, "_tq_stream_headers_sent", False):
                return
            orig_stream_headers(self, 200)
            orig_end_headers(self)
            self._tq_stream_headers_sent = True

        def write_keepalive():
            send_stream_headers()
            with write_lock:
                orig_wfile.write(_SSE_EMPTY_DELTA)
                orig_wfile.flush()

        def keepalive_loop():
            while not stop_ka.wait(_KEEPALIVE_INTERVAL_S):
                try:
                    write_keepalive()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        try:
            if getattr(self, "stream", False):
                try:
                    write_keepalive()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    logging.info("client disconnected before stream start")
                    return
                self.wfile = _LockedWriter(orig_wfile, write_lock)
                ka_thread = threading.Thread(target=keepalive_loop, daemon=True)
                ka_thread.start()
            return orig_handle(self, request, stop_words)
        except (BrokenPipeError, ConnectionResetError):
            logging.info("client disconnected during prefill")
            return
        finally:
            stop_ka.set()
            if ka_thread is not None:
                ka_thread.join(timeout=1)
            self.wfile = orig_wfile
            _reset_held_mistral_tool_text()

    generate._turboquant_chat_compat_patched = True
    server.ResponseGenerator.generate = generate
    server.APIHandler._set_completion_headers = _set_completion_headers
    server.APIHandler._set_stream_headers = _set_stream_headers
    server.APIHandler.end_headers = end_headers
    server.APIHandler.handle_completion = handle_completion
    print("[TurboQuant] Mistral chat transcripts sanitized; SSE keepalives while queued; template errors return 400.")


def _patch_mlx_lm_tool_eos_flush():
    """Preserve tool state when EOS maps to None so mlx-lm can flush tool_text.

    mlx-lm maps EOS to ``None`` in the state machine. That last token overwrites
    ``prev_state``, and the post-loop flush never runs. Rewrite None back to the
    previous state so Devstral ``</s>`` still stops generation but the tool call
    is parsed.
    """
    try:
        from dataclasses import replace
        import mlx_lm.server as server
    except ImportError:
        return

    if getattr(server._process_control_tokens, "_turboquant_tool_eos_patched", False):
        return

    _orig = server._process_control_tokens

    def _process_control_tokens(ctx, token_stream):
        last_state = "normal"
        for tok in _orig(ctx, token_stream):
            if tok.state is not None:
                last_state = tok.state
                yield tok
            else:
                yield replace(tok, state=last_state)

    _process_control_tokens._turboquant_tool_eos_patched = True
    server._process_control_tokens = _process_control_tokens
    print("[TurboQuant] mlx-lm keeps tool state through EOS so tool calls flush.")


def _patch_mlx_lm_tokenizer_config():
    """Patch mlx_lm load paths with model-family tokenizer defaults."""
    try:
        import mlx_lm
        import mlx_lm.tokenizer_utils as tok_utils
        import mlx_lm.utils as utils
    except ImportError:
        return

    if not getattr(utils.load, "_turboquant_mistral_regex_patched", False):
        _orig_load = utils.load

        def load(path_or_hf_repo, tokenizer_config=None, *args, **kwargs):
            tokenizer_config = _prepare_tokenizer_config(path_or_hf_repo, tokenizer_config)
            return _orig_load(path_or_hf_repo, tokenizer_config, *args, **kwargs)

        load._turboquant_mistral_regex_patched = True
        utils.load = load
        mlx_lm.load = load

        _orig_sharded_load = utils.sharded_load

        def sharded_load(*args, **kwargs):
            repo = args[0] if args else kwargs.get("repo")
            kwargs["tokenizer_config"] = _prepare_tokenizer_config(
                repo, kwargs.get("tokenizer_config")
            )
            return _orig_sharded_load(*args, **kwargs)

        sharded_load._turboquant_mistral_regex_patched = True
        utils.sharded_load = sharded_load

    if not getattr(tok_utils.load, "_turboquant_mistral_regex_patched", False):
        _orig_tok_load = tok_utils.load

        def load_tokenizer(model_path, tokenizer_config_extra=None, eos_token_ids=None):
            extra = _prepare_tokenizer_config(model_path, tokenizer_config_extra)
            return _orig_tok_load(model_path, extra, eos_token_ids)

        load_tokenizer._turboquant_mistral_regex_patched = True
        tok_utils.load = load_tokenizer

    _patch_mistral_tool_call_regex()
    _patch_mistral_text_tool_promote()
    _patch_mlx_lm_tool_eos_flush()
    _patch_mlx_lm_chat_template_compat()


def apply_turboquant_cache(model=None, k_theta_bits: int = 8, k_radius_bits: int = 8, v_theta_bits: int = 3, v_radius_bits: int = 8, fp16_sink_size: int = 128):
    try:
        import mlx_lm.models.cache as cache_module
    except ImportError:
        print("[TurboQuant] Ошибка: mlx-lm не установлен.")
        return

    _patch_mlx_lm_tokenizer_config()

    class PatchedCache(TurboQuantKVCache):
        def __init__(self, head_dim: int = 0, n_kv_heads: int = 0, is_boundary: bool = False, **kwargs):
            super().__init__(
                head_dim=head_dim, 
                n_kv_heads=n_kv_heads, 
                k_theta_bits=k_theta_bits, 
                k_radius_bits=k_radius_bits,
                v_theta_bits=v_theta_bits,
                v_radius_bits=v_radius_bits,
                fp16_sink_size=fp16_sink_size,
                is_boundary=is_boundary
            )

    cache_module.KVCache = PatchedCache
    
    if hasattr(cache_module, 'make_prompt_cache'):
        _original_make = cache_module.make_prompt_cache
        def patched_make_prompt_cache(model, max_kv_size=None):
            if hasattr(model, "make_cache"):
                caches = model.make_cache()
                tq = [c for c in caches if isinstance(c, PatchedCache)]
                for i, c in enumerate(tq):
                    if i < 2 or i >= len(tq) - 2:
                        c.is_boundary = True
                return caches
            
            caches = []
            num_layers = len(model.layers)
            for i, l in enumerate(model.layers):
                is_boundary = i < 2 or i >= num_layers - 2
                
                h_dim = getattr(l, "head_dim", None)
                if h_dim is None and hasattr(l, "self_attn"):
                    h_dim = getattr(l.self_attn, "head_dim", None)
                if h_dim is None and hasattr(model, "args"):
                    args = model.args
                    if hasattr(args, "head_dim"): h_dim = args.head_dim
                    elif hasattr(args, "hidden_size") and hasattr(args, "num_attention_heads"):
                        h_dim = args.hidden_size // args.num_attention_heads
                h_dim = h_dim or 128
                        
                n_kv = getattr(l, "n_kv_heads", None)
                if n_kv is None and hasattr(l, "self_attn"):
                    n_kv = getattr(l.self_attn, "num_key_value_heads", getattr(l.self_attn, "n_kv_heads", None))
                n_kv = n_kv or getattr(l, "n_heads", 8)

                caches.append(PatchedCache(head_dim=h_dim, n_kv_heads=n_kv, is_boundary=is_boundary))
            return caches
        cache_module.make_prompt_cache = patched_make_prompt_cache

    print(f"[TurboQuant] Глобальный патч установлен: mlx_lm.models.cache.KVCache подменен.")
    print(f"[TurboQuant] Настройки: K-bits (theta={k_theta_bits}, radius={k_radius_bits}), V-bits (theta={v_theta_bits}, radius={v_radius_bits}). Attention Sink: первые {fp16_sink_size} токенов.")
    print(f"[TurboQuant] Умная слоистая изоляция (Boundary V) включена для первых и последних 2 слоев.")
