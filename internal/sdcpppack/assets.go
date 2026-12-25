package sdcpppack

// Pinned from
// https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/tags/master-1247-bb5af6a.
// Upstream publishes no checksums, so each archive was downloaded once and
// hashed. Only releases that ship shared libraries are listed: there is no
// Linux CUDA or Linux arm64 package, and macOS ships one Metal build that the
// CPU target reuses.
type Asset struct {
	Name   string
	Size   int64
	SHA256 string
}

var Packages = map[string][]Asset{
	"linux-amd64-cpu": {
		{"sd-master-bb5af6a-bin-Linux-Ubuntu-24.04-x86_64.zip", 35377312, "4324c505189a32cffefe0317af798e6f03a172d2ae577b7bf573b9c1bde2d690"},
	},
	"linux-amd64-amd": {
		{"sd-master-bb5af6a-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip", 45991965, "9ef7ac5041f41d8d18a0b850105db188912d06b6b95c58d70c22b5e6e2d28750"},
	},
	"darwin-arm64-metal": {
		{"sd-master-bb5af6a-bin-Darwin-macOS-26.7.3-arm64.zip", 48617939, "7e4271f0fad6053888d6e8714048944717870102e97c0dda3239456509505e56"},
	},
	// The macOS package is a single Metal build; a CPU target reuses it.
	"darwin-arm64-cpu": {
		{"sd-master-bb5af6a-bin-Darwin-macOS-26.7.3-arm64.zip", 48617939, "7e4271f0fad6053888d6e8714048944717870102e97c0dda3239456509505e56"},
	},
	"windows-amd64-cpu": {
		{"sd-master-bb5af6a-bin-win-cpu-x64.zip", 20659824, "01bb986dbeeadded7592326d5444922abb2e757066c0cd34a191175021441a58"},
	},
	"windows-amd64-amd": {
		{"sd-master-bb5af6a-bin-win-vulkan-x64.zip", 32690540, "e7eb629d08ba95cb8352e4262e6c11f9151db61631c83619287dc916ca7cb59e"},
	},
}
