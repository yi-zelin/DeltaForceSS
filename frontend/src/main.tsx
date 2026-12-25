import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { advanceStation, changeMode, clock, currentItem, initialStations, nextOperationIndex, orderedQueue, planFirstItem, producedCount } from './manufacturing'
import type { QueueItem, Station } from './manufacturing'
import { QueueEditor } from './QueueEditor'
import { ItemOptionLabel, ItemPicker } from './ItemPicker'
import { useQueueDrag } from './useQueueDrag'
import './styles.css'

const images = import.meta.glob('../assets/*.png', { eager: true, import: 'default' }) as Record<string, string>

type UpdateStation = (station: Station) => Station

const modeControls = {
  loop: { label: '循环模式', icon: '⟳', next: 'queue' },
  queue: { label: '队列模式', icon: '☷', next: 'disabled' },
  disabled: { label: '禁用', icon: '⊘', next: 'loop' },
} as const

function ModeToggle({ station, update }: { station: Station; update: (change: UpdateStation) => void }) {
  const mode = modeControls[station.enabled ? station.mode : 'disabled']
  return <button className="mode-toggle mode-display" type="button"
    aria-label={station.name + '当前模式：' + mode.label + '，点击切换到' + modeControls[mode.next].label}
    onClick={event => {
      event.stopPropagation()
      update(previous => {
        if (!previous.enabled) return { ...changeMode(previous, 'loop'), enabled: true }
        if (previous.mode === 'queue') return { ...previous, enabled: false }
        return changeMode(previous, 'queue')
      })
    }}>
    <span aria-hidden="true">{mode.icon}</span>{mode.label}
  </button>
}

function isEmptyStation(station: Station) {
  return station.status === 'idle' && station.operationDelay === null
}

function StationCard({ station, active, nextOperation, select, update }: {
  station: Station; active: boolean; nextOperation: boolean; select: () => void; update: (change: UpdateStation) => void
}) {
  const empty = isEmptyStation(station)
  const mode = modeControls[station.enabled ? station.mode : 'disabled']
  return <article data-selection-area className={'station' + (active ? ' selected' : '')} onClick={select}>
    <div className="station-heading">
      <h2><button className="station-select" aria-pressed={active} onClick={select}>{station.name}</button></h2>
      <div className="station-tags">
        {!station.enabled && <span className="station-tag neutral">已禁用</span>}
        {station.status === 'idle' && !empty && <span className="station-tag neutral">未开始</span>}
        {station.status === 'complete' && <span className="station-tag complete">已完成</span>}
        {station.mode === 'loop' && station.nextItem !== undefined && <span className="replacement-tag">替换</span>}
        {nextOperation && <span className="next-operation-tag">下次操作</span>}
      </div>
    </div>
    {empty ? <>
      <button type="button" className="idle-station" disabled={!station.enabled}
        aria-label={station.name + '空闲中，选择制造物品'} onClick={event => {
          event.stopPropagation()
          select()
        }}>
        <span aria-hidden="true">＋</span>空闲中
      </button>
      <ModeToggle station={station} update={update} />
    </> : <>
      <img className="station-image" src={images['../assets/' + station.image + '.png']} alt="" />
      <div className="station-item-text">
        <span role="img" aria-label={mode.label} title={mode.label}>{mode.icon}</span>
        <span>{station.options[currentItem(station)]}</span>
      </div>
      <div className="countdown">
        <span>◷　剩余时间</span>
        <div className="time">{station.status === 'making' && station.remaining !== null ? clock(station.remaining) : '—'}</div>
      </div>
    </>}
  </article>
}

function ProductionStats({ stations }: { stations: Station[] }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const produced = stations.reduce((total, station) => total + producedCount(station), 0)
  return <>
    <button className="stats-trigger" type="button" aria-haspopup="dialog" onClick={() => dialog.current?.showModal()}>
      已制造 <strong>{produced}</strong> 件
    </button>
    <dialog className="stats-dialog" ref={dialog} aria-labelledby="stats-title" closedby="any">
      <div className="panel-heading">
        <h2 id="stats-title">制造明细</h2>
        <button className="stats-close" type="button" aria-label="关闭制造明细" onClick={() => dialog.current?.close()}>×</button>
      </div>
      <div className="production-breakdown">{stations.map(station => <section key={station.name}>
        <h3>{station.name}<span>{producedCount(station)} 件</span></h3>
        <ul>{station.options.map((option, index) => station.produced[index] > 0 &&
          <li key={option}><span>{option}</span><span>{station.produced[index]} 件</span></li>)}</ul>
      </section>)}</div>
    </dialog>
  </>
}

function QueueCard({ station, edit, update }: {
  station: Station; edit: () => void; update: (change: UpdateStation) => void
}) {
  const keys = useRef(new WeakMap<QueueItem, number>())
  const nextKey = useRef(0)
  const queue = orderedQueue(station)
  function move(from: number, to: number) {
    const original = station.queue
    update(previous => {
      if (previous.queue !== original || previous.queueIndex !== station.queueIndex) return previous
      const reordered = orderedQueue(previous)
      const [entry] = reordered.splice(from, 1)
      reordered.splice(to, 0, entry)
      return { ...previous, queue: reordered, queueIndex: 0, quantityDone: from === 0 || to === 0 ? 0 : previous.quantityDone }
    })
  }
  const drag = useQueueDrag(move)
  return <section className="station queue-card" data-selection-area aria-label={station.name + '制造详情'}>
    <div className="queue-card-heading"><h2>{station.name}制造详情</h2><button className="edit" onClick={edit}>编辑</button></div>
    <ol className="queue-vertical" ref={drag.rows} onPointerMove={drag.pointerMove} onLostPointerCapture={drag.end}>
      {queue.slice(0, 4).map((entry, index) => {
        if (!keys.current.has(entry)) keys.current.set(entry, nextKey.current++)
        const key = keys.current.get(entry)
        return <li key={key} data-sort-key={key}>
          <div className={'queue-card-row' + (index === 0 ? ' current' : '') + (drag.dragging === index ? ' dragging' : '')}>
            <button className="queue-item-name" disabled={queue.length < 2}
              onPointerDown={event => drag.start(event, index)}
              onKeyDown={event => {
                if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return
                const next = index + (event.key === 'ArrowUp' ? -1 : 1)
                if (next < 0 || next >= Math.min(4, queue.length)) return
                event.preventDefault()
                move(index, next)
              }} title="按住名称拖动排序">{station.options[entry.item]}</button>
            <span>{index === 0 ? (station.quantityDone + 1) + ' / ' + entry.quantity : '× ' + entry.quantity}</span>
          </div>
        </li>
      })}
    </ol>
    <ModeToggle station={station} update={update} />
  </section>
}

function IdleItemList({ station, choose }: { station: Station; choose: (item: number) => void }) {
  return <section className="station queue-card idle-picker" data-selection-area aria-label={station.name + '选择物品'}>
    <div className="queue-card-heading"><h2>{station.name} · 选择物品</h2></div>
    <ul className="idle-item-list">{station.options.map((name, index) => <li key={name}>
      <button type="button" onClick={() => choose(index)}><ItemOptionLabel name={name} /></button>
    </li>)}</ul>
  </section>
}

function ReplacementCard({ station, update }: { station: Station; update: (change: UpdateStation) => void }) {
  return <section className="station queue-card" data-selection-area aria-label={station.name + '制造详情'}>
    <div className="queue-card-heading">
      <h2>{station.name}制造详情</h2>
      <ItemPicker label="替换下一轮" triggerText="替换" options={station.options} value={station.nextItem}
        change={item => update(previous => ({ ...previous, nextItem: item === currentItem(previous) ? undefined : item }))} />
    </div>
    <div className="queue-vertical replacement-items">
      <div className="queue-card-row current">
        <strong>{station.options[currentItem(station)]}</strong>
        <span>{station.status === 'idle' ? '待制造' : station.status === 'complete' ? '已完成' : '当前制造'}</span>
      </div>
      {station.nextItem !== undefined && <div className="queue-card-row">
        <strong>{station.options[station.nextItem]}</strong>
        <button type="button" className="clear-replacement" aria-label="取消下一轮替换"
          onClick={() => update(previous => ({ ...previous, nextItem: undefined }))}>取消</button>
      </div>}
    </div>
    <ModeToggle station={station} update={update} />
  </section>
}

function SettingHelp({ id, label, description }: { id: string; label: string; description: string }) {
  return <span className="setting-help">
    <button type="button" aria-label={label + '说明'} aria-describedby={id}>?</button>
    <span id={id} className="setting-tooltip" role="tooltip">{description}</span>
  </span>
}

function App() {
  const [stations, setStations] = useState(initialStations)
  const [running, setRunning] = useState(true)
  const [active, setActive] = useState<number | null>(null)
  const [editing, setEditing] = useState(false)
  const selected = active === null ? null : stations[active]
  const showNeighbor = selected && (!isEmptyStation(selected) || selected.enabled)
  const queueSlot = active !== null && showNeighbor ? (active === stations.length - 1 ? active - 1 : active + 1) : null

  const nextOperation = nextOperationIndex(stations)

  useEffect(() => {
    if (!running) return
    const interval = window.setInterval(() => setStations(previous => previous.map(advanceStation)), 1000)
    return () => window.clearInterval(interval)
  }, [running])

  useEffect(() => {
    if (active === null || editing) return
    function clearOutside(event: PointerEvent) {
      if (!(event.target instanceof Element) || !event.target.closest('[data-selection-area]')) setActive(null)
    }
    function clearOnEscape(event: KeyboardEvent) {
      if (event.key === 'Escape' && !document.querySelector(':popover-open, dialog[open]')) setActive(null)
    }
    document.addEventListener('pointerdown', clearOutside)
    document.addEventListener('keydown', clearOnEscape)
    return () => {
      document.removeEventListener('pointerdown', clearOutside)
      document.removeEventListener('keydown', clearOnEscape)
    }
  }, [active, editing])

  function update(index: number, change: UpdateStation) {
    setStations(previous => previous.map((station, position) => position === index ? change(station) : station))
  }

  function saveQueue(queue: QueueItem[], openedAt: number) {
    if (active === null) return
    update(active, station => {
      if (running && producedCount(station) !== openedAt) return station
      const quantityDone = running && queue[0].item === currentItem(station)
        ? Math.min(station.quantityDone, queue[0].quantity - 1)
        : 0
      return { ...station, queue, queueIndex: 0, quantityDone }
    })
    setEditing(false)
  }

  return <div className="app">
    <header className="titlebar"><strong>DeltaForceSS</strong><span className="divider" /><span>特勤处自动制造</span><span className={running ? 'status running' : 'status'}>{running ? '运行中' : '已停止'}</span>
      <button className="settings-trigger" type="button" popoverTarget="advanced-settings" aria-label="高级设置" title="高级设置">
        <svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
          <path d="M9.5 3h5l.5 2.3 1.5.9 2.2-.7 2.5 4.3-1.7 1.6v1.2l1.7 1.6-2.5 4.3-2.2-.7-1.5.9-.5 2.3h-5L9 18.7l-1.5-.9-2.2.7-2.5-4.3 1.7-1.6v-1.2L2.8 9.8l2.5-4.3 2.2.7L9 5.3z" />
          <circle cx="12" cy="12" r="2.7" />
        </svg>
      </button>
      <div id="advanced-settings" className="settings-popover" popover="auto" role="group" aria-labelledby="settings-title">
        <h2 id="settings-title">高级设置</h2>
        <div className="settings-fields">
          <div className="settings-project">
            <a href="https://github.com/yi-zelin/DeltaForceSS" target="_blank" rel="noreferrer">GitHub · yi-zelin/DeltaForceSS</a>
            <p>点个收藏吧，这对我很重要，谢谢。</p>
          </div>
          <label>OCR 程序路径<input placeholder="例如 C:\Program Files\Tesseract-OCR\tesseract.exe" /></label>
          <div className="setting-option">
            <label><input type="checkbox" /> 后台模式</label>
            <SettingHelp id="background-mode-help" label="后台模式" description="一轮运行结束后会最小化游戏。长时间在后台运行会导致游戏断开网络连接。" />
          </div>
          <div className="setting-option">
            <label><input type="checkbox" /> 调试模式</label>
            <SettingHelp id="debug-mode-help" label="调试模式" description="将一轮运行中的所有截图保存在 ./log 文件夹中。" />
          </div>
        </div>
      </div>
    </header>
    <main>
      <section className="stations" aria-label="制造部门">
        {stations.map((station, index) => <div className="station-slot" key={station.name}>
          <div className={'slot-face station-face' + (queueSlot === index ? ' face-hidden' : '')} inert={queueSlot === index}>
            <StationCard station={station} active={index === active} nextOperation={index === nextOperation}
              select={() => setActive(index)} update={change => update(index, change)} />
          </div>
          <div className={'slot-face queue-face' + (queueSlot === index ? '' : ' face-hidden')} inert={queueSlot !== index}>
            {queueSlot === index && selected && active !== null &&
              (isEmptyStation(selected) ? <IdleItemList station={selected} choose={item => {
                update(active, station => planFirstItem(station, item))
                setActive(null)
              }} /> : !selected.enabled ? <section className="station queue-card" data-selection-area aria-label={selected.name + '制造详情'}>
                <div className="queue-card-heading"><h2>{selected.name}制造详情</h2></div>
                <ModeToggle station={selected} update={change => update(active, change)} />
              </section> : selected.mode === 'queue' ? <QueueCard key={selected.name} station={selected} edit={() => setEditing(true)}
                update={change => update(active, change)} />
                : <ReplacementCard station={selected} update={change => update(active, change)} />)}
          </div>
        </div>)}
      </section>
    </main>
    <footer>
      <ProductionStats stations={stations} />
      <button className={'run-toggle ' + (running ? 'stop' : 'primary')} onClick={() => setRunning(!running)}>
        <span className={'run-icon' + (running ? '' : ' start-icon')} aria-hidden="true" />
        {running ? '停止运行' : '开始运行'}
      </button>
    </footer>
    {editing && selected && <QueueEditor station={selected} running={running} close={() => setEditing(false)} save={saveQueue} />}
  </div>
}

createRoot(document.getElementById('root')!).render(<App />)
