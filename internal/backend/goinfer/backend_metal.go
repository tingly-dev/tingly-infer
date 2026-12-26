//go:build metal && darwin

package goinfer

import _ "github.com/townsendmerino/goinfer/backend/metal" // register the opt-in decoder backend
