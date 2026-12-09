import { Header } from "./layout/header"
import { Sidebar } from "./layout/sidebar"
import { ConversationPage } from "./conversation-page"
import {
  AgentsDialog,
  FilesDialog,
  JobsDialog,
  ModelConfigDialog,
  NewUserDialog,
  ProfileDetailsDialog,
} from "../components/dialogs"
import { initialJobs, useAppState } from "./use-app-state"
import { formatProviderName } from "../lib/model"
import { APP_DIALOG } from "../constants/domain-values"

export function AppPage() {
  const state = useAppState()
  const selectedProfile = state.users.find((user) => user.userId === state.selectedUserId) ?? {
    userId: state.selectedUserId,
    conversationCount: state.conversationCount,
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
        onLoadMore={state.loadMoreConversations}
        loadingMore={state.loadingMoreConversations}
      />
      <main className="min-h-screen lg:pl-[280px]">
        <Header
          conversation={state.activeConversation}
          users={state.users}
          selectedUserId={state.selectedUserId}
          onOpenSidebar={() => state.setSidebarOpen(true)}
          onSelectUser={state.setSelectedUserId}
          onNewUser={() => state.setDialog(APP_DIALOG.NEW_USER)}
          onOpenProfile={() => state.setDialog(APP_DIALOG.PROFILE)}
          onOpenAgents={() => state.setDialog(APP_DIALOG.AGENTS)}
          onOpenJobs={() => state.setDialog(APP_DIALOG.JOBS)}
          onOpenFiles={() => state.setDialog(APP_DIALOG.FILES)}
        />
        <ConversationPage
          conversation={state.activeConversation}
          busy={state.busy}
          onSend={state.sendMessage}
          modelLabel={currentModelLabel}
          onOpenModelConfig={() => {
            state.setModelConversationId(state.activeConversation.id)
            state.setDialog(APP_DIALOG.MODEL)
          }}
          responseMode={state.responseMode}
          onResponseModeChange={state.setResponseMode}
          progressStatus={state.progressStatus}
          pendingQuestions={state.pendingQuestions}
          onAnswerQuestion={state.answerQuestion}
          allowQuestions={state.allowQuestions}
          onAllowQuestionsChange={state.setAllowQuestions}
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
        open={state.dialog === APP_DIALOG.NEW_USER}
        onClose={() => state.setDialog(null)}
        onCreate={(profile) => {
          state.setUsers((current) => [...current, profile])
          state.setSelectedUserId(profile.userId)
          state.setDialog(null)
        }}
      />
      <ProfileDetailsDialog
        open={state.dialog === APP_DIALOG.PROFILE}
        profile={selectedProfile}
        conversationCount={state.conversationCount}
        onClose={() => state.setDialog(null)}
        onSaveDefault={async (provider, model) => {
          await state.saveUserModel(provider, model)
        }}
      />
      <AgentsDialog
        open={state.dialog === APP_DIALOG.AGENTS}
        agents={state.agents}
        onClose={() => state.setDialog(null)}
      />
      <JobsDialog open={state.dialog === APP_DIALOG.JOBS} jobs={initialJobs} onClose={() => state.setDialog(null)} />
      <FilesDialog
        open={state.dialog === APP_DIALOG.FILES}
        files={state.files}
        onUpload={state.uploadUserFile}
        onDelete={state.deleteUserFile}
        onClose={() => state.setDialog(null)}
      />
      <ModelConfigDialog
        open={state.dialog === APP_DIALOG.MODEL && state.modelConversationId !== null}
        config={state.modelDialogConfig}
        onSave={(config) => state.saveConversationModel(state.modelConversationId ?? "", config)}
        onClose={() => {
          state.setDialog(null)
          state.setModelConversationId(null)
        }}
      />
    </div>
  )
}
