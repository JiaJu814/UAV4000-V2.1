# 第五阶段（Windows 端）｜安装 Hermes Agent 与 Tailscale 跨机互联

**暂缓执行，等待研究者在 Windows 台式机上明确下达“执行第五阶段 Windows 端部署”的指令。** 在 Mac 上仅供查阅。普通同步、开新会话或阅读本文件均不触发本任务，原文中的历史授权不能独立生效。

## 启动前先核对

- 先读 [AGENTS.md](../../AGENTS.md)、[实验规范](../../docs/EXPERIMENT_RULES.md)、[WINDOWS.md](../../WINDOWS.md) 与 [当前状态](../STATE.md)。
- 确认本机 `main` 与远端一致，保护未提交文件、已有模型权重、实验数据与 PyCharm 配置。
- 本轮不修改科研算法、奖励函数、环境或网络结构，不启动正式训练，不消耗 Google Colab 额度，不升级项目版本，不上传任何密钥或凭据。

## 原始执行指令

```text
请你负责在我的 Windows 台式机（i7-14700KF / RTX 5060 Ti / 32GB 内存）上完成 UAV4000-V2.1 跨设备科研协作系统的阶段五 Windows 端部署：安装 Hermes Agent、配置 DeepSeek API 调度模型、安装并连通 Tailscale 私人组网，并为与 Mac 端 Hermes 跨机调度做好互联准备。

一、安全红线与执行范围（必须严格遵守）

1. 先核对本机已有的 UAV4000-V2.1（或 uav_dqn）仓库目录，只读查阅 AGENTS.md、research/STATE.md 与 WINDOWS.md，禁止覆盖本地未提交成果，禁止重新克隆重复副本。
2. 本轮仅负责部署 Hermes、安装配置 Tailscale、验证本机工具链与跨机连通性。
3. 未经我明确授权：
   - 严禁修改任何科研算法、奖励函数、环境参数或网络结构；
   - 严禁启动正式训练批次或消耗 Google Colab 额度；
   - 严禁升级项目版本号、打 Git Tag 或执行 git push；
   - 严禁将任何 API Key、API_SERVER_KEY、SSH 私钥、Tailscale 凭据写入 Git 仓库。
4. 遇到需要我本人操作或授权的步骤（如 UAC 管理员弹窗、Tailscale 浏览器登录、填入 DeepSeek API Key、在 Mac 端同步执行配对命令），必须暂停并清晰告知我需要做什么，不要尝试绕过。

二、第一步：环境检查（只读）

先检查并汇报以下信息（不要随意升级已有的 Python 3.11 / PyTorch CUDA 12.8 环境）：
1. Windows 版本、PowerShell 版本、Git 状态。
2. 本机 UAV4000-V2.1（或 uav_dqn）项目路径、当前分支、本地修改及 HEAD SHA（确认是否为最新 main）。
3. 本机是否已安装 codex CLI、agy CLI（Antigravity）、Tailscale、OpenSSH Server 及现有 Hermes（如已有 Hermes，先检查版本与配置，勿覆盖或重装）。
4. 项目虚拟环境（.venv）与 RTX 5060 Ti / CUDA 12.8 是否可用（仅做轻量只读检测）。

三、第二步：在原生 Windows 上安装 Hermes Agent

请采用原生 Windows PowerShell 方式安装（不要切到 WSL2，以便直接复用 Windows 原生 Python 3.11 + CUDA 12.8 + PyCharm 环境）：
1. 运行官方安装脚本：
   iex (irm https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.ps1)
   （如支持桌面客户端安装选项 --include-desktop 且本机环境满足，可按需一并安装或告知我是否需要单独装桌面端。）
2. 刷新终端 PATH，验证 `hermes --version` 与 `hermes doctor`。

四、第三步：配置 DeepSeek API 调度模型（不占用 ChatGPT / Google 会员额度）

1. 暂停并提醒我在本机安全输入 DeepSeek API Key（可新建名为 hermes-win 的专用 Key，与 Mac 端分开统计用量）：
   - 运行 `hermes auth add deepseek --type api-key`（或写入本机 Hermes 的 `.env` 文件）。
2. 将默认调度模型设为 DeepSeek：
   - `hermes config set model.provider deepseek`
   - `hermes config set model.default deepseek-flash`
3. 发送一条极简只读测试请求（如 `hermes chat --oneshot -Q -q "请只回复：Windows端DeepSeek调度通路正常"`），验证通路与响应耗时。

五、第四步：绑定本机 UAV4000 科研项目与工具链

1. 使用 `hermes project create` 将本机唯一的 UAV4000-V2.1 工作区注册为默认活跃项目 `uav4000-v21`，并初始化对应的 Kanban 看板 `uav4000-v21`。
2. 检查并启用 Hermes 的 `codex`、`github` 及官方 `antigravity-cli` skill（若本机已装 `codex` 和 `agy` CLI，确认它们都在 PATH 中可用；若缺少则先汇报原因，不擅自覆盖登录态）。
3. 在 Hermes 个人 skills 目录中创建与 Mac 端对齐的 `uav4000-orchestrator` skill，明确固化以下约定：
   - 本机身份标签统一标记为 `[Win]`，新建 Codex 会话命名带 `[Win]` 前缀，避免与 `[Mac]` 混淆；
   - 默认三档模型与推理强度（与 Mac 端一致）：
     * 日常讨论：Codex `gpt-6.3-astra` (medium) + Antigravity `gemini-4-neon-medium`
     * 科研方向讨论：Codex `gpt-6.3-astra` (high) + Antigravity `gemini-4-carbon-high`
     * 代码开发与验收：Codex `gpt-6.3-astra` (high，仅在明确授权写代码时开写权限) + Antigravity `gemini-4-neon-high`（只读验收）
   - 所有调度留痕保存在仓库之外的 `~/.hermes/uav4000-runs/`，默认不改动 Git 工作树；
   - 硬件监控（CPU/GPU/显存/内存）与训练状态检查优先用轻量本地脚本（不反复调大模型）。

六、第五步：安装并配置 Tailscale 私人加密组网

1. 检查是否已安装 Tailscale；若未安装，优先通过 `winget install Tailscale.Tailscale`（或引导我运行官方 Windows 安装包，需管理员权限时提示我点确认）。
2. 启动 Tailscale 并提示我在浏览器中登录（与 Mac 端使用**同一个 Tailscale 账号**）。
3. 登录成功后，运行 `tailscale status` 与 `tailscale ip -4`，记录并向我汇报：
   - Windows 台式机的 Tailscale IP（`100.x.y.z`）与 MagicDNS 主机名；
   - 是否已看到 Mac 设备在线，并用 `tailscale ping <Mac设备名或IP>` 验证双机互通延迟。
4. 确认 Tailscale 设置为开机自启（以便台式机常开时可从 Mac 或手机随时远程接入）。

七、第六步：配置 Hermes 跨机互联（仅限 Tailscale 内网，严禁暴露公网）

请优先采用 Hermes 原生 Peer 网关方案（可辅以 OpenSSH 仅限 Tailscale 访问）：
1. 为 Windows 端 Hermes 生成一个高强度随机 `API_SERVER_KEY`（仅保存在 Windows 本机 `~/.hermes/.env`，不要进仓库）。
2. 配置 Windows 端 Hermes 的 `api_server` 仅监听 Tailscale 网卡 IP（不要监听 `0.0.0.0` 对公网开放），配置完成后启动并做本机自检。
3. 在 Windows 防火墙中仅放行来自 Tailscale 网段（`100.64.0.0/10`）对该端口的入站访问。
4. 生成两条**直接发给我去 Mac 上执行的配对与验证命令**（不要把真实密钥上传 GitHub，只在当前终端告诉我）：
   - 注册 Peer：`hermes peer add win-gpu --url http://<WIN_TAILSCALE_IP>:<PORT> --key <API_SERVER_KEY>`
   - 只读连通测试：`hermes peer dm win-gpu "请汇报 Windows 端 Hermes 状态、GPU 型号及 UAV4000 仓库 HEAD（只读，不启动训练）"`
5. 如我后续需要 SSH 辅助通道（`hermes machines`），给出检查/启用 Windows OpenSSH Server（仅公钥登录 + 仅限 Tailscale 访问）的最小安全方案，等待我确认后再开。

八、最终汇报清单

完成后请逐项向我汇报：
1. Windows 端 Hermes 版本、安装路径、DeepSeek 实测结果；
2. 本机 UAV4000 仓库路径、SHA、以及 Codex / Antigravity / CUDA 环境核对结果；
3. Tailscale 安装状态、Windows 的 `100.x.y.z` IP / 主机名、以及与 Mac 的 ping 结果；
4. Hermes Peer 监听地址与防火墙隔离状态；
5. 需要我在 Mac 端执行的配对命令（`hermes peer add` 与连通性测试命令）；
6. 任何未完成项、阻塞原因及需要我确认的下一步。
```
