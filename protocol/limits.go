package protocol

// Request and response bounds shared by every transport. The server applies
// them to HTTP bodies; a different host can apply them to its own framing.
const (
	// MaxTextBytes bounds prompt text independently of image and audio
	// payloads, and bounds one text field of a multipart request.
	MaxTextBytes = 32 << 10

	// Media bounds mirror internal/media defaults. They live here because the
	// body budget is a wire rule, and the pairing is asserted by a server test
	// so the two packages cannot drift.
	MaxImages     = 4
	MaxImageBytes = 8 << 20
	MaxAudios     = 4
	MaxAudioBytes = 8 << 20

	// MaxBodyBytes leaves room for base64 image or audio data (4/3 of the
	// decoded limit plus small JSON overhead) on top of the text budget. A
	// request cannot combine the two media kinds, so only the larger budget is
	// needed; the decoder runs before that rule can be checked.
	MaxBodyBytes = MaxTextBytes + max(MaxImages*(MaxImageBytes*4/3+2048),
		MaxAudios*(MaxAudioBytes*4/3+2048)) + 64<<10

	// MaxEmbedBodyBytes bounds one embedding request.
	MaxEmbedBodyBytes = 4 << 20
	// MaxRerankBodyBytes bounds one rerank request.
	MaxRerankBodyBytes = 4 << 20
	// MaxImageBodyBytes bounds one JSON image generation request.
	MaxImageBodyBytes = 64 << 10

	// MaxImageInputBytes bounds each input image of an edit request: the init
	// image and the mask are capped independently.
	MaxImageInputBytes = 16 << 20
	// MaxImageEditBodyBytes bounds a multipart edit: two input images at their
	// individual caps plus text fields and framing.
	MaxImageEditBodyBytes = 2*MaxImageInputBytes + 1<<20

	// MaxSpeechBytes bounds one encoded upload before the runtime's own limit.
	// OpenAI documents 25 MB; matching it keeps the development surface honest.
	MaxSpeechBytes = 25 << 20
	// MaxSpeechBodyBytes bounds the multipart envelope around an upload.
	MaxSpeechBodyBytes = MaxSpeechBytes + 1<<20

	// MaxBatchBytes and MaxBatchItems keep the development batch endpoint
	// bounded. The production batch surface belongs to Tingly Box, which can
	// use file uploads and durable jobs.
	MaxBatchBytes = 1 << 20
	MaxBatchItems = 1024

	// MaxEmbedInputs mirrors the engine's per-request text limit.
	MaxEmbedInputs = 2048
	// MaxRerankDocuments bounds one rerank request. Documents above the
	// embedding engine's per-call limit are chunked, but the count stays
	// bounded so a tiny body cannot fan out into many native calls.
	MaxRerankDocuments = MaxEmbedInputs

	// MaxCompletionPrompts bounds one legacy completion prompt array.
	MaxCompletionPrompts = 64
	// MaxCompletionLogprobs is OpenAI's legacy upper bound.
	MaxCompletionLogprobs = 5
)
