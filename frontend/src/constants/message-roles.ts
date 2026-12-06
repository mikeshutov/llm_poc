export const MESSAGE_ROLE_USER = "user" as const
export const MESSAGE_ROLE_ASSISTANT = "assistant" as const
export const MESSAGE_ROLE_THINKING = "thinking" as const

export type MessageRole = typeof MESSAGE_ROLE_USER | typeof MESSAGE_ROLE_ASSISTANT | typeof MESSAGE_ROLE_THINKING
