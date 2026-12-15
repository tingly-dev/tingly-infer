//go:build !windows

package isolate

import (
	"os"
	"os/exec"
)

// attach passes the child's pipe ends as file descriptors 3 and 4.
func attach(cmd *exec.Cmd, in, out *os.File) {
	cmd.ExtraFiles = []*os.File{in, out}
	cmd.Env = append(cmd.Env, EnvChannel+"=3,4")
}
