package runtime

import "github.com/tingly-dev/tingly-infer/internal/model"

// ValidateModel fingerprints cfg's weights and projector and applies the same
// option resolution an instance uses when it loads, without opening a backend.
// It lets operator checks surface configuration that NewManager would reject.
// The descriptor is returned even when the options fail, so a report can still
// name the model and its digest.
func ValidateModel(cfg ModelConfig) (model.Spec, error) {
	spec, err := resolveSpec(cfg)
	if err != nil {
		return model.Spec{}, err
	}
	if _, err := cfg.Options.resolve(spec); err != nil {
		return spec, err
	}
	return spec, nil
}

// ValidateImageModel resolves an image model's components and applies the
// admission options an image instance uses, without loading sd.cpp.
func ValidateImageModel(cfg ModelConfig) (ImageSpec, error) {
	spec, err := ResolveImageModel(cfg)
	if err != nil {
		return spec, err
	}
	if _, err := imageOptions(cfg.Options); err != nil {
		return spec, err
	}
	return spec, nil
}

// ValidateSpeechModel resolves a whisper model and applies the admission
// options a speech instance uses, without loading whisper.cpp.
func ValidateSpeechModel(cfg ModelConfig) (SpeechSpec, error) {
	spec, err := ResolveSpeechModel(cfg)
	if err != nil {
		return spec, err
	}
	if _, err := speechOptions(cfg.Options); err != nil {
		return spec, err
	}
	return spec, nil
}
