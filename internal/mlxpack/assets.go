package mlxpack

// Pinned MLX runtime for macOS arm64.
//
// The macOS `mlx` wheel is only the Python package and its extension; the
// native libraries live in `mlx-metal`, which the `mlx` wheel depends on:
//
//	mlx_metal-0.32.5-py3-none-macosx_14_0_arm64.whl
//	  mlx/lib/libmlx.dylib     the MLX runtime (Metal backend included)
//	  mlx/lib/mlx.metallib     Metal kernels loaded next to libmlx.dylib
//	  mlx/share/cmake/MLX      CMake package used to build mlx-c
//
// Both wheels are pinned by size and SHA-256, and so are the two members we
// install. libmlxc.dylib has no official prebuilt binary: it is built from
// mlx-c commit 3a68346 (the revision whose CMakeLists fetches MLX 0.32.5).
// script/mlxrt/build.sh performs that build; the flags are recorded here.
//
// To refresh the pin: bump mlx.MLXVersion/MlxCCommit and mlxpack.Version,
// then read the new wheel digests from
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
		mlxVersion: "0.32.5",
		python:     "3.12",
		wheels: []wheel{
			{
				name:   "mlx-0.32.5-cp312-cp312-macosx_14_0_arm64.whl",
				url:    "https://files.pythonhosted.org/packages/e1/54/f82a1fe2a82f105ab97233963a2070b40210cc6e7ffad840fcb70befa1b5/mlx-0.32.5-cp312-cp312-macosx_14_0_arm64.whl",
				size:   675709,
				sha256: "d3564cd8286642ce93d74f7a303899c15a45705278766a09c34fa155da4489c4",
			},
			{
				name:   "mlx_metal-0.32.5-py3-none-macosx_14_0_arm64.whl",
				url:    "https://files.pythonhosted.org/packages/82/9f/de0f97f5f59cef6335c5a22ce9f262da0f1743f70e7ab080286f5fb3bdee/mlx_metal-0.32.5-py3-none-macosx_14_0_arm64.whl",
				size:   45802982,
				sha256: "c662c3543b9c5da2cbe121269cdf099d14447a48dac2d4d3e96965df3629c787",
			},
		},
		files: []member{
			{
				wheel:  "mlx_metal-0.32.5-py3-none-macosx_14_0_arm64.whl",
				path:   "mlx/lib/libmlx.dylib",
				file:   "libmlx.dylib",
				size:   21823712,
				sha256: "2b59923a28080f99d6bff87cf9432f1da5bc641ffab03df6bb8daece764cc2c7",
			},
			{
				wheel:  "mlx_metal-0.32.5-py3-none-macosx_14_0_arm64.whl",
				path:   "mlx/lib/mlx.metallib",
				file:   "mlx.metallib",
				size:   153125744,
				sha256: "ec8ff5107227f9f683f1d61c7940dbfc2a90fb199bf41dce11beb0db5393fca0",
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
