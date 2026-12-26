//go:build cuda && linux

package goinfer

import _ "github.com/townsendmerino/goinfer/backend/cuda" // register the opt-in decoder backend
