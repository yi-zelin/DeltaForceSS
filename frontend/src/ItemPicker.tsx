import { useId, useRef } from 'react'
import { itemMetadata } from './itemMetadata'
import type { Department } from './manufacturing'

export function ItemOptionLabel({ department, name }: { department: Department; name: string }) {
  const level = itemMetadata(department, name)?.level
  return <span className="item-picker-label" data-level={level != null && level >= 2 && level <= 6 ? level : undefined}>{name}</span>
}

export function ItemPicker({ department, label, options, value, change, placeholder, triggerText }: {
  department: Department; label: string; options: string[]; value: number | undefined
  placeholder?: string; triggerText?: string; change: (value: number) => void
}) {
  const id = useId()
  const trigger = useRef<HTMLButtonElement>(null)
  const menu = useRef<HTMLDivElement>(null)

  const text = value === undefined ? placeholder ?? label : options[value]

  function choose(index: number) {
    menu.current?.hidePopover()
    change(index)
    trigger.current?.focus()
  }

  return <>
    <button ref={trigger} type="button" className={triggerText ? 'edit' : 'item-picker-trigger'} popoverTarget={id}
      aria-label={text === label ? label : label + '：' + text} aria-haspopup="listbox">
      <span>{triggerText ?? text}</span>{!triggerText && <span className="item-picker-chevron" aria-hidden="true" />}
    </button>
    <div ref={menu} id={id} popover="auto" className={'item-picker-menu' + (triggerText ? ' compact-item-menu' : '')} role="listbox" aria-label={label}
      onToggle={event => {
        if (event.currentTarget.matches(':popover-open')) {
          (event.currentTarget.querySelector<HTMLButtonElement>('[aria-selected="true"]') ?? event.currentTarget.querySelector('button'))?.focus()
        }
      }}
      onKeyDown={event => {
        const items = [...event.currentTarget.querySelectorAll<HTMLButtonElement>('button')]
        const current = items.indexOf(document.activeElement as HTMLButtonElement)
        let next: number
        switch (event.key) {
          case 'ArrowDown': next = Math.min(current + 1, items.length - 1); break
          case 'ArrowUp': next = Math.max(current - 1, 0); break
          case 'Home': next = 0; break
          case 'End': next = items.length - 1; break
          default: return
        }
        event.preventDefault()
        items[next]?.focus()
      }}>
      {options.map((name, index) => <button key={name} type="button" role="option" aria-selected={index === value}
        onClick={() => choose(index)}>
        <ItemOptionLabel department={department} name={name} />{index === value && <span aria-hidden="true">✓</span>}
      </button>)}
    </div>
  </>
}
