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
| `tingly-infer_<version>_<os>_<arch>.tar.gz` / `.zip` | 可执行文件、项目许可证、第三方组件声明（`THIRD_PARTY_NOTICES.md`）与 Go 模块许可记录及全文（`THIRD_PARTY_LICENSES.txt`），归档根目录直接放文件 |
| `SHA256SUMS` | 每个归档的 SHA-256，格式为 `<digest>  <name>` |
| `manifest.json` | 版本、提交、时间，以及每个归档和其中文件的字节数与摘要 |

构建脚本会重新解压每个归档、逐个核对摘要，并在宿主系统与目标一致时执行归档内二进制核对 `--version`。`VERSION` 缺省时使用 `git describe`，本地无标签时为提交短哈希。设置 `SOURCE_DATE_EPOCH` 可固定归档时间戳与二进制的构建时间，使同一份源码产出相同字节。

`THIRD_PARTY_LICENSES.txt` 在构建前由 `script/licenses` 从实际链接进二进制的 Go 模块生成（四个发布目标取并集）。它包含三部分：逐模块表（路径、版本、许可类型、该模块 `LICENSE`/`COPYING` 中的版权行、项目地址、上游许可原文链接与源码链接）、按许可类型去重的许可正文（MIT/BSD 只附一份标准条款，版权行逐模块保留；自定义文本单独成节）、以及上游 NOTICE 原文。许可数据来自模块缓存，缺失许可文件或版权行会让发布失败，而不是静默省略。链接与许可类型来自 `internal/notices/components.json`；某个链接模块没有对应条目、没有许可链接或声明类型与文件不符时，发布直接失败。模块按路径排序、行尾统一为 LF，因此同一份模块图生成相同字节；`go run ./script/licenses -check`（`task licenses:check`、`script/check generated` 与容器构建都会执行）在文件过期时失败。归档里的两个第三方文件都是必需的。llama.cpp、stable-diffusion.cpp、MLX 与 mlx-c 不是 Go 模块，不编译进二进制，也不随归档分发，因此只有链接，它们的说明在 `THIRD_PARTY_NOTICES.md`。

任何 `Linux`、`macOS` 或 `Windows` 主机都可以执行交叉构建；`task build:matrix` 只验证编译与 `go vet`，不代表目标平台能加载动态库或推理。

## 发布运行的取消与重跑

发布工作流的并发组包含引用类型，但真正防止打断的是 `cancel-in-progress`：标签运行设为 false，重复推送同名 tag 或对 tag 手动触发只会排队等待当前发布结束；分支与 PR 运行保留取消自己过期运行的行为，它们的 `github.ref` 本来就不会与 tag 相同，因此与 tag 的发布互不相干。这样限制是因为 `gh release create` 与 `gh release upload` 分步进行，中途取消会留下只带部分 `dist/*` 的 release，而 `install.sh` 仍会把它当作完整版本下载。上传使用 `--clobber` 按资产名整份替换，重跑不会产生重复资产，并会覆盖上次留下的部分文件；上传结束后一个只读权限的 `verify` job 用 `go run ./script/release -check-release -version "$VERSION" -out dist`（本地等价命令为 `task release:check VERSION=<tag> OUT=dist`）列出 release 上的资产，逐个核对四个归档、`SHA256SUMS` 与 `manifest.json` 是否存在且字节数与构建产物一致，缺任何一项该 job 都会失败而不是报告成功。发布失败或被取消后，修复问题并对该 tag 重跑工作流（`gh workflow run release.yml --ref <tag>`）即可：release 已存在时上传走 `--clobber`，不存在时重新 `gh release create --verify-tag`。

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

脚本只使用 `curl`、`tar`（Windows 归档还需要 `unzip`）和 `sha256sum`、`shasum` 或 `openssl` 之一。它只发布 `linux/amd64`、`linux/arm64`、`darwin/arm64`、`windows/amd64`，其他组合在下载前直接报错。它在安装前会运行下载到的二进制核对版本；脚本内部不通过管道执行任何远程内容。`BASE_URL` 指向的目录布局与 GitHub release 相同：`<BASE_URL>/<version>/<asset>` 和 `<BASE_URL>/<version>/SHA256SUMS`；它只替换下载地址，解析“最新版本”仍访问 GitHub，因此镜像站或无法访问 GitHub 的主机必须同时设置 `VERSION=vX.Y.Z`。

## 首次运行

`install.sh` 只把二进制放进 `$PREFIX/bin`。运行时、模型和服务配置由 `setup` 一次装好：

```sh
sh install.sh
tingly-infer setup --yes                    # 运行时 + 起始模型 + ~/.tingly-infer/service.yaml
tingly-infer doctor                         # 离线核对二进制、运行时与模型文件
tingly-infer -config ~/.tingly-infer/service.yaml -host 127.0.0.1
# 另一个终端
curl -sS http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-0.5b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":32}'
```

`setup` 结束时打印本次安装对应的 `serve` 与 `curl` 命令；上面的目录、模型 ID 和端口是 `--dir`、`--model` 的默认值。它可以重复执行：已有且摘要一致的文件只做校验，不重新下载，也不会覆盖已修改的 `service.yaml`。常用选项是 `--model`、`--dir`、`--endpoint`、`--offline`、`--no-lib`，完整语义见[首次运行设计](.design/setup.md)。

### 无网络主机

`setup` 需要下载运行时和权重。完全离线时先在可联网主机准备同一份目录，导出 bundle，再传入目标主机导入：

```sh
# 可联网主机，在部署目录内执行
tingly-infer bundle export --config service.yaml --out infer-bundle.tar.gz
# 离线主机
tingly-infer bundle import infer-bundle.tar.gz --dest ~/.tingly-infer
tingly-infer doctor --dir ~/.tingly-infer
```

导入在写文件前逐项校验清单与摘要，`--dry-run` 只验证并打印计划。格式、分割方式与安全边界见[离线与内网部署](.design/bundle.md)。`slim` 镜像不含权重和运行库，离线部署同样先导入 bundle，再挂载对应目录。

## 容器镜像

`Dockerfile` 是一个多阶段构建，产出两个以 `--target` 选择的镜像。两者都以非 root 用户 `65532` 运行，暴露 `18191`，`HEALTHCHECK` 访问 `/readyz`（设置了 `TINGLY_INFER_API_KEY` 时自动携带 bearer），模型和运行库位于 `/data` 卷。

| 目标 | 内容 | 需要的挂载 |
|---|---|---|
| `slim` | 仅二进制 | `/data/models/model.gguf`，以及一个扁平运行库目录（直接包含 `libllama.so` 等文件，例如 `lib/b13368/linux-<arch>-cpu`）挂载到 `/data/lib` |
| `cpu` | 二进制、`setup` 生成的 `/data/service.yaml`、llama.cpp CPU 运行库、SmolLM2 135M Q8_0 | 无；只有替换模型或运行库时才挂载 |

两个镜像都在 `/usr/share/doc/tingly-infer/` 放置 `THIRD_PARTY_NOTICES.md` 与 `THIRD_PARTY_LICENSES.txt`；`tingly-infer licenses` 也会为每个组件打印许可原文链接与正文是否随文件附带。`cpu` 镜像额外再分发 llama.cpp 运行库与演示模型，声明中已明确写出。

```sh
task image:build
# 等价于
docker build --target slim -t tingly-infer:slim .
docker build --target cpu -t tingly-infer:cpu .

docker run --rm -p 18191:18191 --read-only --tmpfs /tmp tingly-infer:cpu

curl -fsS http://127.0.0.1:18191/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"smollm2-135m","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

`cpu` 镜像的构建期执行 `tingly-infer setup --yes --model smollm2-135m --dir /data`：运行时装在 `/data/lib/b13368/linux-<arch>-cpu`，权重装在 `/data/models/smollm2-135m/model.gguf`，服务配置写在 `/data/service.yaml`，`runtime.library` 指向该运行时目录。模型与摘要都来自嵌入的目录（`DEMO_MODEL` 构建参数可换成其他使用 llama.cpp 的条目；镜像类条目需要 stable-diffusion.cpp，构建会直接失败），镜像不再维护第二份手写的 pull 配置；`setup` 下载即校验，运行阶段不再联网。默认配置不预加载，第一次请求时才把权重读入内存。镜像默认不带 API key，绑定 `0.0.0.0` 时所有路由（包括 `/metrics` 与 `/debug/requests`）都对网络可见；对外部署时设置 `TINGLY_INFER_API_KEY`，健康检查会自动携带 bearer。自定义 `-port` 时同时设置 `HEALTHCHECK_PORT` 供探针使用。

镜像标签由发布版本派生，但 Docker 标签语法不允许 `+`，因此 `v1.2.3+build.5` 不能原样使用。[发布脚本](script/release/main.go) 是版本到标签的唯一映射：转小写、把 `+` 换成 `_`；其他 Docker 不允许的字符会在版本校验阶段直接报错（例如以 `.` 或 `-` 开头、超过 128 字符）。`go run ./script/release -print-docker-tag -version <version>` 输出同一结果，本地运行与 CI 不会分叉。归档名和二进制里的版本仍是原始标签（例如 `v1.2.3+build.5`），只有镜像标签是清洗后的 `v1.2.3_build.5`。

要替换模型或运行库，挂载目录并用 `-config` 覆盖默认命令；配置里的 `runtime.library` 写挂载后的绝对路径：

```sh
docker run --rm -p 18191:18191 --read-only --tmpfs /tmp \
  -v "$PWD/models:/data/models:ro" -v "$PWD/lib:/data/lib:ro" \
  -v "$PWD/service.yaml:/data/my-service.yaml:ro" \
  tingly-infer:cpu -config /data/my-service.yaml -host 0.0.0.0
```

`slim` 只含二进制，默认命令读取 `/data/models/model.gguf`，并以 `/data/lib` 作为运行库目录（该目录要直接包含 `libllama.so` 等文件，而不是 `lib/<version>/<target>` 层级）；缺文件会直接报错退出。挂载自己的目录或覆盖命令即可：

```sh
docker run --rm -p 18191:18191 \
  -v "$PWD/models:/data/models:ro" \
  -v "$PWD/lib/b13368/linux-amd64-cpu:/data/lib:ro" \
  tingly-infer:slim
```

只读根文件系统下，`/tmp` 由 tmpfs 提供，`/data` 是可写卷（`cpu` 的内置内容也可以整体换成挂载卷）。GPU 镜像不在当前构建范围内：`cpu` 目标只内置 CPU 运行库。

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

1. 通过 `script/check` 按顺序运行快速检查：`fmt`、`generated`、`tidy`、`docs`、`vet`、`cross`、`test` 各占一个步骤（与本地 `task check` / `go run ./script/check all` 是同一组命令，说明见 [script/check/README.md](script/check/README.md)）；
2. `version` 任务用发布脚本的同一映射解析 Docker 标签；版本无法映射成合法标签时在这里直接失败，不会进入后续构建；
3. 每次运行（推送、标签与 PR）都用发布脚本构建四个平台的归档；归档的自检在脚本内部完成，只有标签运行与手动触发（`workflow_dispatch`）把 `dist` 上传为构建产物（见下节）；
4. 构建 `slim` 与 `cpu` 两个镜像，使用第 2 步解析出的标签，标签推送时登录 GHCR 并推送；
5. `v*` 标签通过后发布归档、`SHA256SUMS` 和 `manifest.json`：release 已存在时 `gh release upload --clobber` 整份替换，不存在时 `gh release create --verify-tag` 新建；随后只读权限的 `verify` job 用 `-check-release` 列出 release 资产，核对四个归档、`SHA256SUMS` 和 `manifest.json` 是否齐全且大小与构建产物一致。`verify` 在 `publish` 成功或失败后都会运行（失败的 publish 正是要检查对象），但 `publish` 被跳过时（例如镜像构建失败）不会运行，避免用“release not found”掩盖真正的失败原因。

Go 模块由 `actions/setup-go` 缓存。镜像构建使用 buildx 的 GitHub Actions 缓存，模型与运行库下载在镜像层缓存命中时不会重复发生。

### 构建产物与配额

归档构建在每次运行中都会执行，并且 `script/release` 会重新解压每个归档、逐文件核对摘要，因此 PR 依靠这一步证明归档仍然正确，而不是依靠事后下载构建产物。`dist` 只作为标签运行与手动触发（`workflow_dispatch`）的构建产物上传：标签运行的 `publish` 与 `verify` 会下载它来创建并核对 release，手动触发则保留在运行页下载归档的用法。PR 与分支推送的上传没有消费者，却会持续占用 Actions 构建产物存储配额（PR #173 的 `archives` job 就是以 `Failed to CreateArtifact: Artifact storage quota has been hit` 失败，与归档是否正确无关）。上传保留默认的 90 天：标签运行本来就少，较长的保留期让发布失败一周以后仍可以“重新运行失败的 job”直接复用这份产物；`if-no-files-found: error` 保证上传的那次运行不会把空产物当成功，PR 运行则由脚本自身的解压核对负责。

发布流程里的所有 action（第一方 `actions/*` 与第三方都一样）固定到完整提交 SHA，避免上游把版本标签移到新代码后，以 `packages: write` 权限运行未经审查的代码。`.github/dependabot.yml` 每周为 `github-actions` 和 `gomod` 打开成组的小版本与补丁更新，并改写 SHA 旁的 `# vX.Y.Z` 注释；新增或升级 action 时保持 SHA 固定，不要改回 `@vN` 形式。
