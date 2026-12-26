import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { PointerEvent } from 'react'
import type { QueueItem, Station } from './manufacturing'
import { orderedQueue, producedCount } from './manufacturing'
import { ItemPicker } from './ItemPicker'

type DraftItem = QueueItem & { id: number }

export function QueueEditor({ station, running, close, save, saveError }: {
  station: Station; running: boolean; saveError?: string; close: () => void; save: (draft: QueueItem[], openedAt: number) => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const rows = useRef<HTMLDivElement>(null)
  const activeDrag = useRef<{ id: number; pointer: number } | null>(null)
  const previousTops = useRef(new Map<string, number>())
  const nextId = useRef(station.queue.length)
  const startDraft = () => orderedQueue(station).map((entry, id) => ({ ...entry, id }))
  const [draft, setDraft] = useState<DraftItem[]>(startDraft)
  const [openedAt, setOpenedAt] = useState(() => producedCount(station))
  const [dragging, setDragging] = useState<number | null>(null)
  const stale = running && openedAt !== producedCount(station)

  useEffect(() => { dialog.current?.showModal() }, [])

  function update(id: number, patch: Partial<QueueItem>) {
    setDraft(previous => previous.map(entry => entry.id === id ? { ...entry, ...patch } : entry))
  }

  useLayoutEffect(() => {
    const controls = rows.current?.querySelectorAll<HTMLElement>('[data-row-id]') ?? []
    for (const row of controls) {
      const content = row.firstElementChild
      const before = previousTops.current.get(row.dataset.rowId!)
      if (before === undefined || !content) continue
      const distance = before - row.getBoundingClientRect().top
      content.getAnimations().forEach(animation => animation.cancel())
      if (distance !== 0) {
        content.animate([{ transform: 'translateY(' + distance + 'px)' }, { transform: 'translateY(0)' }],
          { duration: 180, easing: 'cubic-bezier(.2,.75,.25,1)' })
      }
    }
    previousTops.current.clear()
  }, [draft])

  function move(id: number, to: number) {
    const from = draft.findIndex(entry => entry.id === id)
    if (from < 0 || to < 0 || to >= draft.length || from === to) return
    if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      rows.current?.querySelectorAll<HTMLElement>('[data-row-id]').forEach(row => {
        const content = row.firstElementChild
        if (content) previousTops.current.set(row.dataset.rowId!, content.getBoundingClientRect().top)
      })
    }
    setDraft(previous => {
      const from = previous.findIndex(entry => entry.id === id)
      if (from < 0 || to < 0 || to >= previous.length || from === to) return previous
      const reordered = [...previous]
      const [entry] = reordered.splice(from, 1)
      reordered.splice(to, 0, entry)
      return reordered
    })
  }

  function movePointer(event: PointerEvent<HTMLDivElement>) {
    const drag = activeDrag.current
    if (!drag || drag.pointer !== event.pointerId) return
    const bounds = event.currentTarget.getBoundingClientRect()
    if (event.clientY < bounds.top || event.clientY > bounds.bottom) return
    const candidates = Array.from(event.currentTarget.querySelectorAll<HTMLElement>('[data-queue-position]'))
    const target = candidates.find(row => {
      const position = row.getBoundingClientRect()
      return event.clientY >= position.top && event.clientY <= position.bottom
    })
    if (target) move(drag.id, Number(target.dataset.queuePosition))
  }

  return <dialog ref={dialog} onCancel={close} aria-labelledby="editor-title">
    <form onSubmit={event => {
      event.preventDefault()
      if (!stale) save(draft.map(({ item, quantity }) => ({ item, quantity })), openedAt)
    }}>
      <div className="panel-heading"><h2 id="editor-title">编辑{station.name}制造队列</h2><button type="button" aria-label="关闭" onClick={close}>×</button></div>
      <div className="editor-rows" ref={rows} onPointerMove={movePointer}
        onLostPointerCapture={event => {
          if (activeDrag.current?.pointer !== event.pointerId) return
          activeDrag.current = null
          setDragging(null)
        }}>
        {draft.map((entry, index) => {
          return <div data-queue-position={index} data-row-id={entry.id} key={entry.id}>
            <div className={'editor-row' + (dragging === entry.id ? ' dragging' : '')}>
            <button className="drag-handle" title="拖动排序" type="button" aria-label={'拖动第 ' + (index + 1) + ' 项排序，也可使用方向键'} disabled={draft.length < 2}
              onPointerDown={event => {
                if (event.button !== 0) return
                if (activeDrag.current || !rows.current) return
                activeDrag.current = { id: entry.id, pointer: event.pointerId }
                rows.current.setPointerCapture(event.pointerId)
                setDragging(entry.id)
              }}
              onKeyDown={event => {
                if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return
                event.preventDefault()
                move(entry.id, index + (event.key === 'ArrowUp' ? -1 : 1))
              }}><span aria-hidden="true">☰</span></button>
            <ItemPicker department={station.department} label={'物品 ' + (index + 1)} options={station.options} value={entry.item}
              change={item => update(entry.id, { item })} />
            <input aria-label={'数量 ' + (index + 1)} type="number" inputMode="numeric" value={Number.isNaN(entry.quantity) ? '' : entry.quantity} min="1" max="999" required onChange={event => update(entry.id, { quantity: event.target.valueAsNumber })} />
            <button type="button" aria-label={'删除第 ' + (index + 1) + ' 项'} disabled={draft.length === 1} onClick={() => setDraft(previous => previous.filter(item => item.id !== entry.id))}>×</button>
          </div>
          </div>
        })}
        <button type="button" onClick={() => {
          const id = nextId.current++
          setDraft(previous => [...previous, { item: 0, quantity: 1, id }])
        }}>＋ 添加物品</button>
        {saveError && <div className="queue-notice" role="alert">{saveError}</div>}
        {stale && <div className="queue-notice" role="status">当前制造已更新。<button type="button" onClick={() => {
          setDraft(startDraft())
          setOpenedAt(producedCount(station))
        }}>重新加载队列</button></div>}
      </div>
      <div className="editor-actions"><button type="button" onClick={close}>取消</button><button className="primary" type="submit" disabled={stale || draft.length === 0}>保存队列</button></div>
    </form>
  </dialog>
}
