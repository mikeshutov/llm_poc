import { useState } from "react"
import { Search } from "lucide-react"
import { Button } from "../ui/button"

const examples = ["summarize this document", "compare these approaches"]

export function SearchWorkspace() {
  return (
    <section className="mx-auto flex min-h-[calc(100vh-4rem)] w-full max-w-4xl flex-col px-5 py-14 sm:px-10 sm:py-20">
      <div className="mb-10 max-w-2xl">
        <p className="mb-3 text-sm font-medium text-[#d8d3c7]">Agent workspace</p>
        <h1 className="text-3xl font-semibold tracking-[-0.03em] sm:text-4xl">What are you looking for?</h1>
        <p className="mt-4 max-w-xl text-[15px] leading-7 text-muted-foreground">Ask questions, explore ideas, and get a clear response tailored to your needs.</p>
      </div>
      <SearchBox />
      <div className="mt-auto flex items-center gap-2 pt-16 text-xs text-[#aaa79e]"><div className="h-1.5 w-1.5 rounded-full bg-emerald-400" /> Ready to search <span className="ml-1 text-[#4b4a46]">|</span> Streamlit remains available alongside this preview</div>
    </section>
  )
}

function SearchBox() {
  const [query, setQuery] = useState("")

  return (
    <div className="rounded-xl border border-[#d9d5cc] bg-[#f4f1e9] p-2 text-[#292927] shadow-sm">
      <div className="flex items-center gap-3 px-3 py-3">
        <Search aria-hidden="true" className="shrink-0 text-muted-foreground" size={18} />
        <input aria-label="Ask the assistant" autoFocus className="min-w-0 flex-1 bg-transparent text-sm outline-none placeholder:text-muted-foreground" placeholder={'Try "help me understand this topic"'} value={query} onChange={(event) => setQuery(event.target.value)} />
        <Button size="sm">Search</Button>
      </div>
      <div className="flex flex-wrap gap-2 border-t border-border px-3 pt-3">
        <span className="text-xs text-muted-foreground">Try an example:</span>
        {examples.map((example, index) => <span key={example} className="flex items-center gap-2"><button className="text-xs text-primary hover:underline" onClick={() => setQuery(example)}>{example}</button>{index < examples.length - 1 && <span className="text-muted-foreground">·</span>}</span>)}
      </div>
    </div>
  )
}
