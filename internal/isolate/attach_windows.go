//go:build windows

package isolate

import (
	"fmt"
	"os"
	"os/exec"
	"syscall"
)

// attach lets the child inherit only the two anonymous pipe handles and
// passes their values, which stay valid in the child, through EnvChannel.
func attach(cmd *exec.Cmd, in, out *os.File) {
	cmd.SysProcAttr = &syscall.SysProcAttr{AdditionalInheritedHandles: []syscall.Handle{syscall.Handle(in.Fd()), syscall.Handle(out.Fd())}}
	cmd.Env = append(cmd.Env, fmt.Sprintf("%s=%d,%d", EnvChannel, in.Fd(), out.Fd()))
}
