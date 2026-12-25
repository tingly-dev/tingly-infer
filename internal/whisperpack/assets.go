package whisperpack

// Pinned from
// https://api.github.com/repos/ggml-org/whisper.cpp/releases/tags/b5907.
// Upstream publishes no checksums, so each archive was downloaded once and
// hashed. Only releases that ship shared libraries are listed. macOS
// publishes an XCFramework of static libraries, so it builds from the pinned
// source instead; see LLAMA.md.
type Asset struct {
	Name   string
	Size   int64
	SHA256 string
}

var Packages = map[string][]Asset{
	"linux-amd64-cpu": {
		{"whisper-bin-ubuntu-x64.tar.gz", 10413708, "a6199027fe5b4239c84171d2bca4c0ff44ec86a515494d5a39b237b212d429bd"},
	},
	"linux-arm64-cpu": {
		{"whisper-bin-ubuntu-arm64.tar.gz", 4623550, "da2e86ac058e1db0281167355428665b82c0d92e4506d186a3894bec55ceefef"},
	},
	"windows-amd64-cpu": {
		{"whisper-bin-x64.zip", 9168428, "ecca07b277d943e9b9f4712856a144b857271a6b333104e511e1988e80db582b"},
	},
}
