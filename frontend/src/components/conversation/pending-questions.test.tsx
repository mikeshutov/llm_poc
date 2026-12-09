import { screen, setupUser, render } from "../../test/test-utils"
import { describe, expect, it, vi } from "vitest"
import { PendingQuestions } from "./pending-questions"

describe("PendingQuestions", () => {
  it("shows one pending question at a time", () => {
    render(
      <PendingQuestions
        questions={[
          {
            question_id: "one",
            turn_id: "turn",
            question: "First question?",
            choices: ["Yes"],
            allow_other: false,
            status: "pending",
          },
          {
            question_id: "two",
            turn_id: "turn",
            question: "Second question?",
            choices: null,
            allow_other: false,
            status: "pending",
          },
        ]}
        onAnswer={vi.fn()}
      />,
    )

    expect(screen.getByText("First question?")).toBeInTheDocument()
    expect(screen.queryByText("Second question?")).not.toBeInTheDocument()
    expect(screen.getByText("1 of 2")).toBeInTheDocument()
  })

  it("submits the visible question", async () => {
    const user = setupUser()
    const onAnswer = vi.fn().mockResolvedValue(undefined)
    render(
      <PendingQuestions
        questions={[
          {
            question_id: "one",
            turn_id: "turn",
            question: "Which option?",
            choices: ["Yes"],
            allow_other: false,
            status: "pending",
          },
        ]}
        onAnswer={onAnswer}
      />,
    )

    await user.selectOptions(screen.getByRole("combobox"), "Yes")
    await user.click(screen.getByRole("button", { name: "Submit answer" }))

    expect(onAnswer).toHaveBeenCalledWith("one", "Yes")
  })

  it("keeps the original total while advancing the question number", () => {
    render(
      <PendingQuestions
        questions={[
          {
            question_id: "one",
            turn_id: "turn",
            question: "Already answered?",
            choices: null,
            allow_other: false,
            status: "answered",
          },
          {
            question_id: "two",
            turn_id: "turn",
            question: "Second question?",
            choices: null,
            allow_other: false,
            status: "pending",
          },
          {
            question_id: "three",
            turn_id: "turn",
            question: "Third question?",
            choices: null,
            allow_other: false,
            status: "pending",
          },
          {
            question_id: "four",
            turn_id: "turn",
            question: "Fourth question?",
            choices: null,
            allow_other: false,
            status: "pending",
          },
        ]}
        onAnswer={vi.fn()}
      />,
    )

    expect(screen.getByText("2 of 4")).toBeInTheDocument()
    expect(screen.getByText("Second question?")).toBeInTheDocument()
    expect(screen.queryByText("Third question?")).not.toBeInTheDocument()
  })

  it("allows free text when Other is enabled", async () => {
    const user = setupUser()
    const onAnswer = vi.fn().mockResolvedValue(undefined)
    render(
      <PendingQuestions
        questions={[
          {
            question_id: "one",
            turn_id: "turn",
            question: "Which option?",
            choices: ["Yes"],
            allow_other: true,
            status: "pending",
          },
        ]}
        onAnswer={onAnswer}
      />,
    )

    await user.selectOptions(screen.getByRole("combobox"), "Other")
    await user.type(screen.getByRole("textbox", { name: /other answer/i }), "Maybe")
    await user.click(screen.getByRole("button", { name: "Submit answer" }))

    expect(onAnswer).toHaveBeenCalledWith("one", "Maybe")
  })

  it("submits a free-text answer with Enter", async () => {
    const user = setupUser()
    const onAnswer = vi.fn().mockResolvedValue(undefined)
    render(
      <PendingQuestions
        questions={[
          {
            question_id: "one",
            turn_id: "turn",
            question: "What should I use?",
            choices: null,
            allow_other: false,
            status: "pending",
          },
        ]}
        onAnswer={onAnswer}
      />,
    )

    await user.type(screen.getByRole("textbox", { name: /answer/i }), "The default")
    await user.keyboard("{Enter}")

    expect(onAnswer).toHaveBeenCalledWith("one", "The default")
  })
})
