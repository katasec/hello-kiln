// Hello Kiln is the simplest possible kiln example.
//
// Shows how to call a local GGUF model, OpenAI, xAI, and Anthropic using kiln
// agents, including a tool call against each provider that supports tools.
//
// The local agent needs no API key. Start a server first:
//
//	goinfer-serve --model hf:unsloth/Qwen3.5-0.8B-GGUF:q4_k_m
//
// Cloud providers run only when their key is set, so any subset works:
//
//	export OPENAI_API_KEY=sk-...
//	export XAI_API_KEY=xai-...
//	export ANTHROPIC_API_KEY=sk-ant-...
//	go run .
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/katasec/kiln"
	"github.com/katasec/kiln/provider/anthropic"
	"github.com/katasec/kiln/provider/openai"
	"github.com/katasec/kiln/provider/xai"
	"github.com/katasec/kiln/tool"
)

// Local model defaults. goinfer serves an OpenAI-compatible API, including the
// Responses API that provider/openai speaks, so no kiln changes are needed to
// talk to it -- only the base URL differs. Override with GOINFER_BASE_URL and
// GOINFER_MODEL to point at a different server or model.
const (
	defaultLocalBaseURL = "http://127.0.0.1:8080/v1"
	defaultLocalModel   = "Qwen3.5-0.8B-Q4_K_M"
)

// addInput is the typed argument struct for the add tool. Kiln derives the
// tool's JSON Schema from it.
type addInput struct {
	A int `json:"a" jsonschema:"description=First number"`
	B int `json:"b" jsonschema:"description=Second number"`
}

// addTool returns a tool the model can call. It prints when it runs, so a real
// tool call is visible rather than inferred from the answer.
func addTool() kiln.Tool {
	return tool.Func[addInput, int]("add", "Adds two numbers and returns their sum",
		func(_ context.Context, in addInput) (int, error) {
			fmt.Printf("  -> tool add(%d, %d) invoked\n", in.A, in.B)
			return in.A + in.B, nil
		})
}

func main() {
	ctx := context.Background()

	localChat := setupLocalAgent(nil)
	localTools := setupLocalAgent([]kiln.Tool{addTool()})
	openAIAgent := setupOpenAIAgent()
	xaiAgent := setupXaiAgent()
	anthropicAgent := setupAnthropicAgent()

	const toolPrompt = "What is 21 + 21? Use the add tool."

	runAgent(ctx, "Local", "Hello! Who made you?", localChat)
	runAgent(ctx, "Local Tools", toolPrompt, localTools)

	runAgent(ctx, "OpenAI", "Hello! Who made you?", openAIAgent)
	runAgent(ctx, "xAI Search", "Find a recent source about xAI and summarize it briefly.", xaiAgent)
	runAgent(ctx, "Anthropic", "Hello! Who made you?", anthropicAgent)

	runAgent(ctx, "OpenAI Tools", toolPrompt, openAIAgent)
	runAgent(ctx, "Anthropic Tools", toolPrompt, anthropicAgent)
}

// setupLocalAgent builds an agent against a local OpenAI-compatible server.
// goinfer ignores the API key on loopback, but the OpenAI SDK requires a
// non-empty one, so a placeholder is passed.
//
// Tools are a parameter rather than always-on: a small local model will call a
// registered tool on prompts that do not need one, so the plain chat agent is
// given none. Larger cloud models do not need this split.
func setupLocalAgent(tools []kiln.Tool) *kiln.Agent {
	config := kiln.Config{
		Provider: openai.New("local",
			openai.Model(envOr("GOINFER_MODEL", defaultLocalModel)),
			openai.WithBaseURL(envOr("GOINFER_BASE_URL", defaultLocalBaseURL)),
		),
		SystemPrompt: "You are a helpful assistant. Keep responses brief.",
		Tools:        tools,
	}

	return newAgent(config)
}

func setupOpenAIAgent() *kiln.Agent {
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		return nil
	}

	// Setup config and context
	config := kiln.Config{
		Provider:     openai.New(key, openai.ModelGPT54Nano),
		SystemPrompt: "You are a helpful assistant. Keep responses brief.",
		Tools:        []kiln.Tool{addTool()},
	}

	return newAgent(config)
}

func setupXaiAgent() *kiln.Agent {
	key := os.Getenv("XAI_API_KEY")
	if key == "" {
		return nil
	}

	// Setup config and context
	config := kiln.Config{
		Provider:     xai.New(key, xai.ModelGrok47, xai.WithWebSearch()),
		SystemPrompt: "You are a helpful assistant. Keep responses brief.",
	}

	return newAgent(config)
}

func setupAnthropicAgent() *kiln.Agent {
	key := os.Getenv("ANTHROPIC_API_KEY")
	if key == "" {
		return nil
	}

	// Setup config and context
	config := kiln.Config{
		Provider:     anthropic.New(key, anthropic.ModelClaudeOpus5),
		SystemPrompt: "You are a helpful assistant. Keep responses brief.",
		Tools:        []kiln.Tool{addTool()},
	}

	return newAgent(config)
}

// newAgent builds an agent or dies. A bad config is a programming error here,
// unlike a missing key or an unreachable server.
func newAgent(config kiln.Config) *kiln.Agent {
	agent, err := kiln.NewAgent(config)
	if err != nil {
		log.Fatal(err)
	}

	return agent
}

// envOr returns the environment variable value, or fallback when it is unset.
func envOr(key string, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}

	return fallback
}

// runAgent asks one agent and prints the answer. A nil agent means its key was
// not set, and a failing call is reported rather than fatal, so one unavailable
// provider does not end the run.
func runAgent(ctx context.Context, name string, prompt string, agent *kiln.Agent) {
	if agent == nil {
		fmt.Printf("\n[%s] skipped: API key not set\n", name)
		return
	}

	resp, err := agent.Ask(ctx, prompt)
	if err != nil {
		fmt.Printf("\n[%s] failed: %v\n", name, err)
		return
	}

	printResponse(name, resp)
}

func printResponse(name string, resp *kiln.AgentResponse) {
	fmt.Printf("\n[%s]\n", name)
	fmt.Println(resp.LastText())
	fmt.Printf("\n[tokens: %d in, %d out]\n", resp.Usage.InputTokens, resp.Usage.OutputTokens)
}
