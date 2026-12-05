import { useState } from "react"
import { Header } from "./components/layout/header"
import { Sidebar } from "./components/layout/sidebar"
import { SearchWorkspace } from "./components/search/search-workspace"
import type { Conversation } from "./types/conversation"

const conversations: Conversation[] = [
  { title: "Explore a new topic", date: "Today" },
  { title: "Compare different approaches", date: "Yesterday" },
  { title: "Summarize recent notes", date: "Yesterday" },
]

function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [activeConversation, setActiveConversation] = useState(0)

  const selectConversation = (index: number) => {
    setActiveConversation(index)
    setSidebarOpen(false)
  }

  return (
    <div className="min-h-screen bg-background text-foreground">
      <Sidebar conversations={conversations} activeConversation={activeConversation} open={sidebarOpen} onClose={() => setSidebarOpen(false)} onNewSearch={() => setActiveConversation(-1)} onSelectConversation={selectConversation} />
      <main className="min-h-screen lg:pl-[280px]">
        <Header onOpenSidebar={() => setSidebarOpen(true)} />
        <SearchWorkspace />
      </main>
    </div>
  )
}

export default App
