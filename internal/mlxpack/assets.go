package mlxpack

// Pinned MLX runtime for macOS arm64.
//
// The macOS `mlx` wheel is only the Python package and its extension; the
// native libraries live in `mlx-metal`, which the `mlx` wheel depends on:
//
//	mlx_metal-0.33.0-py3-none-macosx_15_0_arm64.whl
//	  mlx/lib/libmlx.dylib     the MLX runtime (Metal backend included)
//	  mlx/lib/mlx.metallib     Metal kernels loaded next to libmlx.dylib
//	  mlx/share/cmake/MLX      CMake package used to build mlx-c
//
// Both wheels are pinned by size and SHA-256, and so are the two members we
// install. libmlxc.dylib has no official prebuilt binary: it is built from
// mlx-c commit 3a68346 plus script/mlxrt/patches/mlx-c-0.33.0.patch (the
// MLX 0.33.0 compatibility change from mlx-c PR #150, whose CMakeLists also
// fetches MLX 0.33.0). script/mlxrt/build.sh performs that build; the flags
// are recorded here.
//
// MLX 0.33.0 dropped the macOS 14 wheel; 15 is the oldest platform tag and
// the one pinned here (26/27 wheels exist with larger metallibs).
const minMacOSMajor = 15

//
// To refresh the pin: bump mlx.MLXVersion/MlxCCommit and mlxpack.Version,
// add script/mlxrt/patches/mlx-c-<version>.patch if mlx-c main does not yet
// support the new MLX release (build.sh requires it), then read the new wheel
// digests from
// https://pypi.org/pypi/mlx-metal/<version>/json and
// https://pypi.org/pypi/mlx/<version>/json, extract the members and update
// their digests with sha256sum. `script/mlx -verify-manifest` checks that the
// wheel URLs still serve the pinned bytes.

type wheel struct {
	name   string
	url    string
	size   int64
	sha256 string
}

// member is one file taken out of a wheel and installed under its own name.
type member struct {
	wheel  string // wheel filename
	path   string // path inside the wheel
	file   string // installed file name
	size   int64
	sha256 string
}

// archive is an optional prebuilt libmlxc tarball. It stays nil until we
// publish one (see script/mlxrt/package.sh and .design/mlx.md); the installer
// then builds libmlxc from source instead.
type archive struct {
	name         string
	url          string
	size         int64
	sha256       string
	member       string // path inside the tarball
	memberSize   int64
	memberSHA256 string
}

type mlxcSpec struct {
	commit string
	// flags are the CMake arguments script/mlxrt/build.sh uses, recorded so
	// the pair is reproducible. MLX_DIR points into the venv.
	flags   []string
	archive *archive
}

type spec struct {
	mlxVersion string
	python     string // venv interpreter used for the build fallback
	wheels     []wheel
	files      []member
	mlxc       mlxcSpec
}

var packages = map[string]spec{
	"darwin-arm64": {
		mlxVersion: "0.33.0",
		python:     "3.12",
		wheels: []wheel{
			{
				name:   "mlx-0.33.0-cp312-cp312-macosx_15_0_arm64.whl",
				url:    "https://files.pythonhosted.org/packages/8a/c0/3a36d97dac560ffd1fb7d36d4ffd702c1808881fb0a2b9dedeede2f2aadb/mlx-0.33.0-cp312-cp312-macosx_15_0_arm64.whl",
				size:   688576,
				sha256: "974ab0b9e187299e15bae3d12faf7978d6980e062e4df0bceb66fdb7981144ce",
			},
			{
				name:   "mlx_metal-0.33.0-py3-none-macosx_15_0_arm64.whl",
				url:    "https://files.pythonhosted.org/packages/40/38/cf323af2368b4475c7d61fec941e39c7d70f5c0f1d2908abbb3ee32209a7/mlx_metal-0.33.0-py3-none-macosx_15_0_arm64.whl",
				size:   46719870,
				sha256: "fa23fed91f314ab5582aafc3aef731d16b4f0ac311322363fa604817cdbaa193",
			},
		},
		files: []member{
			{
				wheel:  "mlx_metal-0.33.0-py3-none-macosx_15_0_arm64.whl",
				path:   "mlx/lib/libmlx.dylib",
				file:   "libmlx.dylib",
				size:   22898336,
				sha256: "c3ac705ffb7eb2a7bd0c916e860447ff55bd1db732117b030a6f53f61f2f4d6e",
			},
			{
				wheel:  "mlx_metal-0.33.0-py3-none-macosx_15_0_arm64.whl",
				path:   "mlx/lib/mlx.metallib",
				file:   "mlx.metallib",
				size:   154877232,
				sha256: "159f137974a8b02b409cc89e2e01936f9f31271d844c80cfefde75acc8f50ec2",
			},
		},
		mlxc: mlxcSpec{
			commit: "3a6834635226a4c3d72135ade8a5cbc8fd2cfd76",
			flags: []string{
				"-G Ninja",
				"-DCMAKE_BUILD_TYPE=Release",
				"-DBUILD_SHARED_LIBS=ON",
				"-DMLX_C_BUILD_EXAMPLES=OFF",
				"-DMLX_C_USE_SYSTEM_MLX=ON",
				"-DMLX_DIR=<venv>/lib/python3.12/site-packages/mlx/share/cmake/MLX",
			},
			// No published archive yet: install builds libmlxc from source.
			archive: nil,
		},
	},
}
