package main

import (
	"errors"
	"flag"
	"fmt"
	"io"

	"github.com/tingly-dev/tingly-infer/internal/notices"
)

// runLicenses prints the third-party notices that THIRD_PARTY_NOTICES.md and
// the README tables are generated from.
func runLicenses(args []string, out io.Writer) error {
	flags := flag.NewFlagSet("licenses", flag.ContinueOnError)
	flags.SetOutput(out)
	asJSON := flags.Bool("json", false, "print the component data as JSON")
	flags.Usage = func() {
		fmt.Fprintln(out, "usage: tingly-infer licenses [--json]")
		fmt.Fprintln(out, "Prints the third-party component notices, or the component data as JSON.")
		flags.PrintDefaults()
	}
	if err := parseOperatorFlags(flags, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	doc, err := notices.Load()
	if err != nil {
		return err
	}
	if *asJSON {
		data, err := doc.JSON()
		if err != nil {
			return err
		}
		_, err = out.Write(data)
		return err
	}
	return doc.WriteText(out)
}
