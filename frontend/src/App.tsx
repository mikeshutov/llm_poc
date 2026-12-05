import { useState } from "react"
import { Header } from "./pages/layout/header"
import { Sidebar } from "./pages/layout/sidebar"
import { ConversationPage, buildUserMessage } from "./pages/conversation-page"
import { AgentsDialog, JobsDialog, ModelConfigDialog, NewUserDialog, ProfileDetailsDialog } from "./pages/settings"
import { demoConversations, demoUser } from "./api/mock"
import type { Agent, Conversation, Job, Message, UserProfile } from "./types/domain"

const initialAgents: Agent[] = [{ id: "agent-1", name: "General assistant", description: "A flexible assistant for everyday questions.", enabled: true }]
const initialJobs: Job[] = [{ id: "job-1", name: "Weekly summary", schedule: "Every Monday at 9:00 AM", enabled: false }]

function App() {
  const [conversations, setConversations] = useState<Conversation[]>(demoConversations)
  const [activeId, setActiveId] = useState(demoConversations[0].id)
  const [users, setUsers] = useState<UserProfile[]>([demoUser])
  const [selectedUserId, setSelectedUserId] = useState(demoUser.userId)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [dialog, setDialog] = useState<"profile" | "agents" | "jobs" | "model" | "new-user" | null>(null)
  const [modelConversationId, setModelConversationId] = useState<string | null>(null)

  const activeConversation = conversations.find((conversation) => conversation.id === activeId) ?? conversations[0]

  const createConversation = () => {
    const conversation: Conversation = { id: `conversation-${Date.now()}`, title: "New conversation", updatedAt: "Just now", messages: [] }
    setConversations((current) => [conversation, ...current])
    setActiveId(conversation.id)
    setSidebarOpen(false)
  }

  const deleteConversation = (id: string) => {
    setConversations((current) => { const remaining = current.filter((conversation) => conversation.id !== id); if (!remaining.length) { const fallback = { id: `conversation-${Date.now()}`, title: "New conversation", updatedAt: "Just now", messages: [] }; setActiveId(fallback.id); return [fallback] } if (id === activeId) setActiveId(remaining[0].id); return remaining })
  }

  const appendMessage = (message: Message) => setConversations((current) => current.map((conversation) => conversation.id === activeId ? { ...conversation, title: conversation.title === "New conversation" ? message.content.slice(0, 34) : conversation.title, updatedAt: "Just now", messages: [...conversation.messages, message] } : conversation))

  const sendMessage = (text: string, file?: File) => {
    setBusy(true)
    appendMessage(buildUserMessage(text, file))
    const thinking: Message = { id: `thinking-${Date.now()}`, role: "thinking", content: "Thinking…", createdAt: new Date().toISOString() }
    appendMessage(thinking)
    window.setTimeout(() => {
      setConversations((current) => current.map((conversation) => conversation.id === activeId ? { ...conversation, messages: [...conversation.messages.filter((message) => message.role !== "thinking"), { id: `message-${Date.now()}`, role: "assistant", content: `I’m ready to help with “${text}”. Once the FastAPI turn endpoint is connected, this response will include live agent progress and evidence.`, createdAt: new Date().toISOString(), roundtripId: `turn-${Date.now()}`, sources: [], resultBlocks: [{ id: `result-${Date.now()}`, kind: "markdown", content: "The React conversation surface is now wired for messages, files, sources, feedback, replay, and pending states." }], metadata: { model: "demo-model", duration: "0.4s" } }] } : conversation))
      setBusy(false)
    }, 650)
  }

  const updateFeedback = (messageId: string, value: "up" | "down") => setConversations((current) => current.map((conversation) => ({ ...conversation, messages: conversation.messages.map((message) => message.id === messageId ? { ...message, feedback: value } : message) })))

  return <div className="min-h-screen bg-background text-foreground"><Sidebar conversations={conversations} activeConversation={activeId} open={sidebarOpen} onClose={() => setSidebarOpen(false)} onNewSearch={createConversation} onSelectConversation={(id) => { setActiveId(id); setSidebarOpen(false) }} onDeleteConversation={deleteConversation} onOpenModelConfig={(id) => { setModelConversationId(id); setDialog("model") }} /><main className="min-h-screen lg:pl-[280px]"><Header users={users} selectedUserId={selectedUserId} onOpenSidebar={() => setSidebarOpen(true)} onSelectUser={setSelectedUserId} onNewUser={() => setDialog("new-user")} onOpenProfile={() => setDialog("profile")} onOpenAgents={() => setDialog("agents")} onOpenJobs={() => setDialog("jobs")} /><ConversationPage conversation={activeConversation} busy={busy} onSend={sendMessage} onFeedback={updateFeedback} onReplay={(messageId) => { const message = activeConversation.messages.find((item) => item.id === messageId); if (message) sendMessage(message.content) }} /></main><NewUserDialog open={dialog === "new-user"} onClose={() => setDialog(null)} onCreate={(profile) => { setUsers((current) => [...current, profile]); setSelectedUserId(profile.userId); setDialog(null) }} /><ProfileDetailsDialog open={dialog === "profile"} profile={users.find((user) => user.userId === selectedUserId) ?? demoUser} onClose={() => setDialog(null)} /><AgentsDialog open={dialog === "agents"} agents={initialAgents} onClose={() => setDialog(null)} /><JobsDialog open={dialog === "jobs"} jobs={initialJobs} onClose={() => setDialog(null)} /><ModelConfigDialog open={dialog === "model" && modelConversationId !== null} onClose={() => { setDialog(null); setModelConversationId(null) }} /></div>
}

export default App
