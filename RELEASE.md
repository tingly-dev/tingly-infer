# 发行、安装与容器

[快速开始](README.zh-CN.md#快速开始) · [使用指南](GUIDE.md) · [动态库安装](LLAMA.md#动态库安装) · [设计索引](.design/README.md)

发行包只包含不依赖 CGO 的 `tingly-infer` 可执行文件。权重、llama.cpp 动态库和驱动仍由部署环境提供；容器 CPU 镜像额外内置 CPU 运行库与一个小模型，便于直接验证服务。完整构建和实测记录见 [HISTORY.md](HISTORY.md)。

## 发布产物

在仓库根目录运行以下命令，产物写入 `.local/release`（`OUT=` 可改，CI 使用 `dist`）。

```sh
task release VERSION=v0.1.0
```

任务交叉构建 `linux/amd64`、`linux/arm64`、`darwin/arm64`、`windows/amd64`，全部使用 `CGO_ENABLED=0`，并通过 `-ldflags -X main.version` 写入版本、提交和构建时间。macOS arm64 归档沿用 `task build` 的默认 metal 设备配置，其余目标为 cpu；可以在同一台主机上交叉构建，归档显式记录文件权限。产物包括：

| 文件 | 内容 |
|---|---|
| `tingly-infer_<version>_<os>_<arch>.tar.gz` / `.zip` | 可执行文件与许可证，归档根目录直接放文件 |
| `SHA256SUMS` | 每个归档的 SHA-256，格式为 `<digest>  <name>` |
| `manifest.json` | 版本、提交、时间，以及每个归档和其中文件的字节数与摘要 |

构建脚本会重新解压每个归档、逐个核对摘要，并在宿主系统与目标一致时执行归档内二进制核对 `--version`。`VERSION` 缺省时使用 `git describe`，本地无标签时为提交短哈希。设置 `SOURCE_DATE_EPOCH` 可固定归档时间戳与二进制的构建时间，使同一份源码产出相同字节。

任何 `Linux`、`macOS` 或 `Windows` 主机都可以执行交叉构建；`task build:matrix` 只验证编译与 `go vet`，不代表目标平台能加载动态库或推理。

## 安装脚本

`install.sh` 面向最终用户，不编译、不读取仓库。它解析 GitHub 最新 release（或用 `VERSION=` 固定版本），下载归档和 `SHA256SUMS`，先校验摘要再解压，默认安装到 `~/.local/bin`。

```sh
curl -fsSL https://raw.githubusercontent.com/tingly-dev/tingly-infer/main/install.sh -o install.sh
sh install.sh
```

| 环境变量 | 作用 |
|---|---|
| `VERSION=v0.1.0` | 固定版本，草稿或镜像环境不经 GitHub API |
| `PREFIX=/opt/tingly` | 安装根目录，二进制写入 `$PREFIX/bin` |
| `BASE_URL=https://mirror.example/tingly` | 替换 release 下载地址，便于镜像站 |
| `ALLOW_ROOT=1` | 允许以 root 运行；默认拒绝 |

脚本只使用 `curl`、`tar`（Windows 归档还需要 `unzip`）和 `sha256sum`、`shasum` 或 `openssl` 之一。它只发布 `linux/amd64`、`linux/arm64`、`darwin/arm64`、`windows/amd64`，其他组合在下载前直接报错。它在安装前会运行下载到的二进制核对版本；脚本内部不通过管道执行任何远程内容。`BASE_URL` 指向的目录布局与 GitHub release 相同：`<BASE_URL>/<version>/<asset>` 和 `<BASE_URL>/<version>/SHA256SUMS`。

## 容器镜像

`Dockerfile` 是一个多阶段构建，产出两个以 `--target` 选择的镜像。两者都以非 root 用户 `65532` 运行，暴露 `18191`，`HEALTHCHECK` 访问 `/readyz`（设置了 `TINGLY_INFER_API_KEY` 时自动携带 bearer），模型和运行库位于 `/data` 卷。

| 目标 | 内容 | 用途 |
|---|---|---|
| `slim` | 仅二进制 | 挂载自己的模型与 llama.cpp 运行库 |
| `cpu` | 二进制、llama.cpp CPU 运行库、SmolLM2 135M Q8_0 | `docker run` 后立即可请求 |

```sh
task image:build
# 等价于
docker build --target slim -t tingly-infer:slim .
docker build --target cpu -t tingly-infer:cpu .

docker run --rm -p 18191:18191 --read-only --tmpfs /tmp tingly-infer:cpu

curl -fsS http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"smollm2-135m-instruct-q8-0","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

`cpu` 镜像的配置在 `/etc/tingly-infer/smollm2.yaml`，其中 `runtime.library` 指向 `/data/lib`，模型 `path` 指向 `/data/models`。镜像构建时通过 `tingly-infer pull` 按配置里的 `repo`、`revision`、`sha256` 和 `size` 下载并校验权重；运行阶段不再联网。镜像默认不带 API key，绑定 `0.0.0.0` 时所有路由（包括 `/metrics` 与 `/debug/requests`）都对网络可见；对外部署时设置 `TINGLY_INFER_API_KEY`，健康检查会自动携带 bearer。自定义 `-port` 时同时设置 `HEALTHCHECK_PORT` 供探针使用。要替换模型或运行库，挂载对应目录并覆盖命令：
```sh
docker run --rm -p 18191:18191 --read-only --tmpfs /tmp \
  -v "$PWD/models:/data/models:ro" -v "$PWD/lib:/data/lib:ro" \
  tingly-infer:cpu \
  -model /data/models/my.gguf -lib /data/lib -host 0.0.0.0
```

只读根文件系统下，`/tmp` 由 tmpfs 提供，`/data` 是可写卷。`slim` 的默认命令读取 `/data/models/model.gguf` 与 `/data/lib`，不满足时会直接报错退出；用命令行参数或 `-config` 覆盖即可。GPU 镜像不在当前构建范围内：`cpu` 目标只内置 CPU 运行库。

`task image:smoke` 会以只读根文件系统启动 `cpu` 镜像，等待 `/readyz`，再发送一次聊天请求；它需要可用的 Docker 守护进程和空闲的 `18191` 端口（`PORT=` 可改）。

## 快速拉起依赖与模型

不使用容器时，推荐把权重和运行库分开管理：

```sh
# 只解析并校验配置文件里的下载计划，不联网、不写文件
tingly-infer pull --config config/qwen-0.5b.yaml --dry-run

# 按 source 下载到配置中的路径，复用 HF 缓存与镜像设置
task pull CONFIG=config/qwen-0.5b.yaml

# 安装并校验对应平台的 llama.cpp 运行库
task llama:fetch
task llama:check

# 启动服务
task serve CONFIG=config/qwen-0.5b.yaml
```

`pull` 与 `validate` 只读配置，和启动、热重载共用同一套解析逻辑。权重来源、摘要和缓存规则见[部署前校验与拉取](GUIDE.md#部署前校验与模型拉取)与[模型下载](GUIDE.md#模型下载hfcache)。`lib/`、`.local/` 和权重都在 `.gitignore` 中，发布脚本不会打包它们。

## CI

`.github/workflows/release.yml` 在 push、标签和 PR 上运行：

1. `go vet ./...`、`CGO_ENABLED=0 go test ./...` 和 `task docs:check`；
2. 用发布脚本构建四个平台的归档并上传为构建产物；
3. 构建 `slim` 与 `cpu` 两个镜像，标签推送时登录 GHCR 并推送；
4. `v*` 标签通过后，用 `gh release create` 发布归档、`SHA256SUMS` 和 `manifest.json`。

Go 模块由 `actions/setup-go` 缓存。镜像构建使用 buildx 的 GitHub Actions 缓存，模型与运行库下载在镜像层缓存命中时不会重复发生。
