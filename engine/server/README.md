# q4d_server：OpenAI 兼容服务端

模型常驻显存，一次处理一个请求，其余排队。解码与 `q4d_spec` 用同一套 GPU 投机循环，**只有贪心**。

> 状态（2026-12-15）：HTTP 层已用假引擎测试（16 项全部通过）；GPU 部分的主机代码已对照 CUDA 13 头文件和打过补丁的 llama.cpp 编译通过。**还没有在 RTX 5090 上编译内核、对拍或测速**，步骤见文末。

## 启动

```bash
cmake --build engine/build --target q4d_server -j 10
engine/build/q4d_server -m $M --subvocab engine/data/sub64k_p1.i32 --ctx 32768
```

`-h` 列出全部参数。默认只监听 `127.0.0.1:8080`；对外监听时请设 `--api-key`。启动时会做三次预热生成（捕获 CUDA graph）。

## 接口

| 接口 | 说明 |
|---|---|
| `GET /health` | 就绪与排队数 |
| `GET /v1/models` | 一个模型，名字由 `--alias` 指定 |
| `POST /v1/chat/completions` | 流式（SSE）与非流式 |

- 提示格式按 Qwen4 官方模板：开头总有一行 `Reasoning effort is set to …`，关思考是 `<think></think>`。`q4d_spec` 与已有基准用的是更早的简化格式，两者的输出与速度不能直接对比。
- 思考默认开（`high`，与官方模板相同）。请求里用 `reasoning_effort`（`off`/`none`、`low`、`medium`、`high`、`xhigh`，`medium` 按 `high` 处理）或 `chat_template_kwargs.enable_thinking` 控制；推理内容放在 `reasoning_content`。
- 支持 `max_tokens` / `max_completion_tokens`、`stop`、`stream_options.include_usage`。结尾附 `timings`（引擎侧计时）。
- `temperature` 等采样参数会被忽略，响应头 `X-Q4D-Note` 会注明。
- 工具调用、图片、`n > 1`、`logprobs`、JSON 模式返回 400，不会悄悄忽略。
- 每个请求都重新预填充整段提示，没有前缀缓存，多轮长对话的首 token 会变慢。

## 与 q4d_spec 的实现差别

1. **不重复捕获 graph**：上下文 ≤ 64K 时引擎的 base 恒为 0，提示的 KV 与索引器行从 llama.cpp 拷进引擎自己的 tail（两边行格式相同）；更长时 base 取 32K 的整数倍。代价是提示 KV 在显存里有两份，约 25 KB/token。
2. **预填充只要每块最后一行的 logits**，省掉其余位置的全词表输出与拷贝。
3. **流式**：`k_accept` 每轮把新 token 写进 pinned 主机内存，主机轮询取走；取消标志也经这里传回。未启用流式时这些指针为空，`q4d_spec` 的行为不变。

## 测试

```bash
# HTTP 层，不需要 GPU
cmake --build engine/build --target q4d_server_fake
engine/build/q4d_server_fake -m fake --port 8099 --ctx 4096 --max-queue 2 --no-warmup &
node engine/server/test_server.mjs http://127.0.0.1:8099
```

真引擎在新服务器上按顺序做：

1. 编译 `q4d_spec` 与 `q4d_server`；`cuobjdump --dump-resource-usage` 确认 `k_accept` 的 STACK ≤ 8 B。
2. 回归：`Q4D_VERIFY_CHECK=1 q4d_spec …`，再跑 `bench/adapt24.sh`，确认 GPU == GREEDY、速度与 671 / 427 / 435 相符（`k_accept` 有改动）。
3. `q4d_server -m $M --subvocab … --selftest`：比较两种 attach 的 logits 是否逐位一致，流式输出是否等于引擎单步贪心。必须 PASS。
4. 启动服务后 `node engine/server/test_server.mjs http://127.0.0.1:8080 --real`。
5. `npx llamaperf-bench --endpoint http://127.0.0.1:8080/v1 --engine q4d`，先不加 `--submit`。
