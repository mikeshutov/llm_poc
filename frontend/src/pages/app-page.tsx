import { Header } from "./layout/header"
import { Sidebar } from "./layout/sidebar"
import { ConversationPage } from "./conversation-page"
import { AgentsDialog, JobsDialog, ModelConfigDialog, NewUserDialog, ProfileDetailsDialog } from "./settings"
import { initialJobs, useAppState } from "./use-app-state"
import { formatProviderName } from "../lib/model"

export function AppPage() {
  const state = useAppState()
  const selectedProfile = state.users.find((user) => user.userId === state.selectedUserId) ?? {
    userId: state.selectedUserId,
    displayName: state.selectedUserId || "Loading",
  }
  const currentModelLabel =
    state.activeConversation.modelProvider && state.activeConversation.model
      ? `${formatProviderName(state.activeConversation.modelProvider)} | ${state.activeConversation.model}`
      : "System default"

  return (
    <div className="min-h-screen bg-background text-foreground">
      <Sidebar
        conversations={state.conversations}
        activeConversation={state.activeId}
        open={state.sidebarOpen}
        onClose={() => state.setSidebarOpen(false)}
        onNewSearch={state.createConversation}
        onSelectConversation={(id) => {
          state.setActiveId(id)
          state.setSidebarOpen(false)
        }}
        onDeleteConversation={state.deleteConversation}
        onOpenModelConfig={(id) => {
          state.setModelConversationId(id)
          state.setDialog("model")
        }}
        onLoadMore={state.loadMoreConversations}
        loadingMore={state.loadingMoreConversations}
      />
      <main className="min-h-screen lg:pl-[280px]">
        <Header
          conversationTitle={state.activeConversation.title}
          users={state.users}
          selectedUserId={state.selectedUserId}
          onOpenSidebar={() => state.setSidebarOpen(true)}
          onSelectUser={state.setSelectedUserId}
          onNewUser={() => state.setDialog("new-user")}
          onOpenProfile={() => state.setDialog("profile")}
          onOpenAgents={() => state.setDialog("agents")}
          onOpenJobs={() => state.setDialog("jobs")}
        />
        <ConversationPage
          conversation={state.activeConversation}
          busy={state.busy}
          onSend={state.sendMessage}
          modelLabel={currentModelLabel}
          onOpenModelConfig={() => {
            state.setModelConversationId(state.activeConversation.id)
            state.setDialog("model")
          }}
          onLoadPrevious={() => state.loadPreviousMessages(state.activeConversation.id)}
          loadingPrevious={state.loadingPrevious}
          onFeedback={state.updateFeedback}
          onReplay={(messageId) => {
            const message = state.activeConversation.messages.find((item) => item.id === messageId)
            if (message) state.replayMessage(message.roundtripId ?? message.id)
          }}
        />
      </main>
      <NewUserDialog
        open={state.dialog === "new-user"}
        onClose={() => state.setDialog(null)}
        onCreate={(profile) => {
          state.setUsers((current) => [...current, profile])
          state.setSelectedUserId(profile.userId)
          state.setDialog(null)
        }}
      />
      <ProfileDetailsDialog
        open={state.dialog === "profile"}
        profile={selectedProfile}
        onClose={() => state.setDialog(null)}
        onSaveDefault={async (provider, model) => {
          await state.saveUserModel(provider, model)
        }}
      />
      <AgentsDialog open={state.dialog === "agents"} agents={state.agents} onClose={() => state.setDialog(null)} />
      <JobsDialog open={state.dialog === "jobs"} jobs={initialJobs} onClose={() => state.setDialog(null)} />
      <ModelConfigDialog
        open={state.dialog === "model" && state.modelConversationId !== null}
        conversationId={state.modelConversationId ?? ""}
        onSave={(config) => state.saveConversationModel(state.modelConversationId ?? "", config)}
        onClose={() => {
          state.setDialog(null)
          state.setModelConversationId(null)
        }}
      />
    </div>
  )
}
