import { useLayoutEffect, useRef, useState } from 'react'
import type { PointerEvent } from 'react'

export function useQueueDrag(move: (from: number, to: number) => void) {
  const rows = useRef<HTMLOListElement>(null)
  const gesture = useRef<{ index: number; pointer: number } | null>(null)
  const previous = useRef(new Map<string, number>())
  const [dragging, setDragging] = useState<number | null>(null)

  useLayoutEffect(() => {
    for (const row of rows.current?.querySelectorAll<HTMLElement>('[data-sort-key]') ?? []) {
      const content = row.firstElementChild
      const top = previous.current.get(row.dataset.sortKey!)
      if (top === undefined || !content) continue
      content.getAnimations().forEach(animation => animation.cancel())
      const distance = top - row.getBoundingClientRect().top
      if (distance) content.animate([{ transform: 'translateY(' + distance + 'px)' }, { transform: 'none' }],
        { duration: 180, easing: 'ease-out' })
    }
    previous.current.clear()
  })

  function start(event: PointerEvent<HTMLButtonElement>, index: number) {
    if (event.button !== 0 || gesture.current || !rows.current) return
    const pointer = event.pointerId
    rows.current.setPointerCapture(pointer)
    gesture.current = { index, pointer }
    setDragging(index)
  }

  function end() {
    if (!gesture.current) return
    gesture.current = null
    setDragging(null)
  }

  function pointerMove(event: PointerEvent<HTMLOListElement>) {
    const drag = gesture.current
    if (!drag || drag.pointer !== event.pointerId) return
    const candidates = Array.from(event.currentTarget.querySelectorAll<HTMLElement>('[data-sort-key]'))
    const target = candidates.findIndex(row => {
      const bounds = row.getBoundingClientRect()
      return event.clientY >= bounds.top && event.clientY <= bounds.bottom
    })
    if (target < 0 || target === drag.index || candidates[target].dataset.locked === 'true') return
    if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      for (const row of candidates) {
        const content = row.firstElementChild
        if (content) previous.current.set(row.dataset.sortKey!, content.getBoundingClientRect().top)
      }
    }
    move(drag.index, target)
    drag.index = target
    setDragging(target)
  }

  return { rows, dragging, start, end, pointerMove }
}
