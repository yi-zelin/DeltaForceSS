import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { advanceStation, changeMode, clock, currentItem, initialStations, nextOperationIndex, planFirstItem, producedCount, scheduleQueuedOrLoopItem, setQueuedBatch } from './manufacturing'
import type { QueueItem, Station } from './manufacturing'
import { QueueEditor } from './QueueEditor'
import { ItemOptionLabel, ItemPicker } from './ItemPicker'
import { itemMetadata } from './itemMetadata'
import { useQueueDrag } from './useQueueDrag'
import { connected, useBackend } from './backend'
import type { ExitReason } from './backend'
import './styles.css'

const images = import.meta.glob('../assets/*.png', { eager: true, import: 'default' }) as Record<string, string>

type UpdateStation = (station: Station) => Station

const modeControls = {
  loop: { label: '循环模式', icon: '⟳', next: 'queue' },
  queue: { label: '队列模式', icon: '☷', next: 'disabled' },
  disabled: { label: '禁用', icon: '⊘', next: 'loop' },
} as const

function cycleManufacturingMode(station: Station, resetQueue = false): Station {
  if (!station.enabled) return { ...station, mode: 'loop', selected: -1, nextItem: undefined, enabled: true, queueFinished: false }
  if (station.mode === 'queue') return { ...station, enabled: false, queueFinished: false }
  return resetQueue ? setQueuedBatch(station, station.queue, 0) : changeMode(station, 'queue')
}

function ModeToggle({ station, cycle }: { station: Station; cycle: () => void }) {
  const mode = modeControls[station.enabled ? station.mode : 'disabled']
  return <button className="mode-toggle mode-display" type="button"
    aria-label={station.name + '当前模式：' + mode.label + '，点击切换到' + modeControls[mode.next].label}
    onClick={event => {
      event.stopPropagation()
      cycle()
    }}>
    <span aria-hidden="true">{mode.icon}</span>{mode.label}
  </button>
}

function hasQueue(station: Station) {
  return station.mode === 'queue' && station.queueIndex < station.queue.length
}

function isEmptyStation(station: Station) {
  return station.status === 'idle' && station.operationDelay === null && !hasQueue(station)
}

function displayItem(station: Station) {
  if (station.status === 'unknown' && hasQueue(station)) {
    return station.options[station.queue[station.queueIndex].item]
  }
  if (station.status === 'idle' && station.mode === 'loop' && station.nextItem !== undefined) {
    return station.options[station.nextItem]
  }
  if (station.observedItem === undefined || station.status === 'idle') {
    return station.options[currentItem(station)] ?? '未选物品'
  }
  return station.observedItem ?? '物品待识别'
}

function StationCard({ station, active, nextOperation, select, update }: {
  station: Station; active: boolean; nextOperation: boolean; select: () => void; update: (change: UpdateStation) => void
}) {
  const empty = isEmptyStation(station)
  const preview = hasQueue(station) && (station.status === 'unknown' || station.status === 'idle')
  const name = displayItem(station)
  const hasPlan = station.enabled && (station.mode === 'loop'
    ? (station.nextItem ?? station.selected) >= 0 : station.queueIndex < station.queue.length)
  const unidentified = connected && name === '物品待识别'
  const thumbnail = name === '已有物品'
    ? 'thumbnails/existing.svg'
    : itemMetadata(station.department, name)?.thumbnail
  const defaultImage = images['../assets/' + station.image + '.png']
  const image = thumbnail ? import.meta.env.BASE_URL + thumbnail : defaultImage
  const mode = modeControls[station.enabled ? station.mode : 'disabled']
  return <article data-selection-area className={'station' + (active ? ' selected' : '')} onClick={select}>
    <div className="station-heading">
      <h2><button type="button" className="station-select" aria-pressed={active}>{station.name}</button></h2>
      <div className="station-tags">
        {!station.enabled && <span className="station-tag neutral">已禁用</span>}
        {unidentified && hasPlan && <span className="station-tag neutral">待制造</span>}
        {station.enabled && (preview || (station.status === 'idle' && !empty)) && <span className="station-tag neutral">未开始</span>}
        {!unidentified && station.status === 'complete' && <span className="station-tag complete" title={station.estimatedCompletion ? '按上次读取的倒计时推算，恢复运行后确认' : undefined}>完成</span>}
        {!unidentified && station.status !== 'idle' && station.mode === 'loop' && station.nextItem !== undefined && <span className="replacement-tag">替换</span>}
        {station.status === 'unknown' && !unidentified && !preview && <span className="station-tag neutral">待识别</span>}
        {!unidentified && nextOperation && <span className="next-operation-tag">下轮操作</span>}
      </div>
    </div>
    {empty || unidentified ? <>
      <button type="button" className="idle-station" disabled={!station.enabled}
        aria-label={station.name + (unidentified ? '空闲样式，查看制造详情' : '空闲中，选择制造物品')} onClick={event => {
          event.stopPropagation()
          select()
        }}>
        <span aria-hidden="true">＋</span>空闲中
      </button>
      <ModeToggle station={station} cycle={() => update(cycleManufacturingMode)} />
    </> : <>
      <img className={'station-image' + (thumbnail ? ' item-thumbnail' : '')} src={image} alt=""
        onError={event => {
          if (event.currentTarget.getAttribute('src') !== defaultImage) event.currentTarget.src = defaultImage
        }} />
      <div className="station-item-text">
        <span role="img" aria-label={mode.label} title={mode.label}>{mode.icon}</span>
        <span>{name}{preview && ' × ' + (station.queue[station.queueIndex].quantity - station.quantityDone)}</span>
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

function QueueCard({ station, edit, update, cycleMode }: {
  station: Station; edit: () => void; update: (change: UpdateStation) => void; cycleMode: () => void
}) {
  const keys = useRef(new WeakMap<QueueItem, number>())
  const nextKey = useRef(0)
  const queue = station.queue
  const activeIndex = station.status === 'making'
    ? station.activeQueueIndex === undefined ? station.queueIndex : station.activeQueueIndex
    : null
  const activeEntry = activeIndex === null ? undefined : queue[activeIndex]
  const activeMatches = activeEntry && (!station.observedItem || station.observedItem === station.options[activeEntry.item])

  function move(from: number, to: number) {
    if (from < station.queueIndex || to < station.queueIndex || to >= queue.length) return
    const original = station.queue
    update(previous => {
      if (previous.queue !== original || previous.queueIndex !== station.queueIndex) return previous
      const reordered = [...previous.queue]
      const [entry] = reordered.splice(from, 1)
      reordered.splice(to, 0, entry)
      const movesHead = from === previous.queueIndex || to === previous.queueIndex
      return { ...previous, queue: reordered, quantityDone: movesHead ? 0 : previous.quantityDone }
    })
  }

  const drag = useQueueDrag(move)
  useEffect(() => {
    const list = drag.rows.current
    const row = activeIndex === null ? null : list?.children[activeIndex]
    if (!list || !row) return
    const bounds = list.getBoundingClientRect()
    const position = row.getBoundingClientRect()
    if (position.bottom > bounds.bottom) list.scrollTop += position.bottom - bounds.bottom
    else if (position.top < bounds.top) list.scrollTop += position.top - bounds.top
  }, [activeIndex, drag.rows])

  return <section className="station queue-card" data-selection-area aria-label={station.name + '制造详情'}>
    <div className="queue-card-heading"><h2>{station.name}制造详情</h2><button className="edit" onClick={edit}>编辑</button></div>
    {station.status === 'making' && station.observedItem && !activeMatches &&
      <div className="queue-card-row current"><strong>{station.observedItem}</strong><span>当前制造</span></div>}
    <ol className="queue-vertical queue-details-list" ref={drag.rows} onPointerMove={drag.pointerMove} onLostPointerCapture={drag.end}>
      {queue.map((entry, index) => {
        if (!keys.current.has(entry)) keys.current.set(entry, nextKey.current++)
        const key = keys.current.get(entry)
        const current = index === activeIndex && Boolean(activeMatches)
        const completed = !current && (index < station.queueIndex ||
          (station.status === 'complete' && index === station.queueIndex && station.quantityDone + 1 >= entry.quantity))
        return <li key={key} data-sort-key={key} data-locked={index < station.queueIndex ? true : undefined}>
          <div className={'queue-card-row' + (current ? ' current' : '') + (drag.dragging === index ? ' dragging' : '')}>
            <button className="queue-item-name" disabled={completed || index < station.queueIndex || queue.length - station.queueIndex < 2}
              onPointerDown={event => drag.start(event, index)}
              onKeyDown={event => {
                if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return
                event.preventDefault()
                move(index, index + (event.key === 'ArrowUp' ? -1 : 1))
              }} title={station.options[entry.item]}>{station.options[entry.item]}</button>
            <span>{current ? (station.activeQueueUnit ?? station.quantityDone + 1) + ' / ' + entry.quantity
              : completed ? '已完成' : '× ' + entry.quantity}</span>
          </div>
        </li>
      })}
    </ol>
    <ModeToggle station={station} cycle={cycleMode} />
  </section>
}

function IdleItemList({ station, choose }: { station: Station; choose: (item: number) => void }) {
  return <section className="station queue-card idle-picker" data-selection-area aria-label={station.name + '选择物品'}>
    <div className="queue-card-heading"><h2>{station.name} · 选择物品</h2></div>
    <ul className="idle-item-list">{station.options.map((name, index) => <li key={name}>
      <button type="button" onClick={() => choose(index)}><ItemOptionLabel department={station.department} name={name} /></button>
    </li>)}</ul>
  </section>
}

function ReplacementCard({ station, update, cycleMode }: { station: Station; update: (change: UpdateStation) => void; cycleMode: () => void }) {
  const pending = station.status === 'idle' || station.status === 'unknown'
  const target = station.nextItem ?? station.selected
  const planned = target >= 0 ? station.options[target] : undefined
  const changingReplacement = !pending && station.nextItem !== undefined
  return <section className="station queue-card" data-selection-area aria-label={station.name + '制造详情'}>
    <div className="queue-card-heading">
      <h2>{station.name}制造详情</h2>
      <ItemPicker department={station.department} label={pending ? '更改待制造物品' : '替换下一轮'} triggerText={pending ? '更改' : '替换'}
        options={station.options} value={pending && target >= 0 ? target : station.nextItem}
        change={item => update(previous => previous.status === 'idle' || previous.status === 'unknown'
          ? scheduleQueuedOrLoopItem({ ...previous, selected: item, nextItem: undefined })
          : { ...previous, nextItem: item })} />
    </div>
    <div className="queue-vertical replacement-items">
      {!pending && <div className="queue-card-row current">
        <strong>{displayItem(station)}</strong>
        <span>{station.status === 'complete' ? '已完成' : '当前制造'}</span>
      </div>}
      <div className="queue-card-row">
        <strong>{planned ?? '未安排制造'}</strong>
        {planned && <div className="plan-row-actions">
          <span>{pending ? '待制造' : changingReplacement ? '下一轮' : '循环目标'}</span>
          <button type="button" className="clear-replacement" aria-label={changingReplacement ? '取消下一轮替换' : '取消循环目标'}
            onClick={() => update(previous => changingReplacement
              ? { ...previous, nextItem: undefined }
              : { ...previous, selected: -1, nextItem: undefined, operationDelay: null })}>取消</button>
        </div>}
      </div>
    </div>
    <ModeToggle station={station} cycle={cycleMode} />
  </section>
}

function SettingHelp({ id, label, description }: { id: string; label: string; description: string }) {
  return <span className="setting-help">
    <button type="button" aria-label={label + '说明'} aria-describedby={id}>?</button>
    <span id={id} className="setting-tooltip" role="tooltip">{description}</span>
  </span>
}

const exitMessages = {
  resolution: {
    title: '游戏分辨率不符合要求',
    description: '请将游戏分辨率设为 1920 × 1080、2560 × 1440 或 3840 × 2160，再开始运行。',
  },
  page: {
    title: '当前游戏页面不正确',
    description: '请切换到游戏内的特勤处制造页面，再开始运行。',
  },
  ocr: { title: '无法运行 OCR', description: '请检查 OCR 程序路径和中文语言包。' },
  runtime: { title: '运行时发生错误', description: '请检查错误详情后再开始运行。' },
} as const


function ExitDialog({ reason, detail, close }: { reason: ExitReason; detail?: string; close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const message = exitMessages[reason]
  useEffect(() => {
    const element = dialog.current
    if (element && !element.open) element.showModal()
  }, [])

  return <dialog ref={dialog} className="exit-dialog" role="alertdialog" aria-labelledby="exit-title"
    aria-describedby="exit-reason" onClose={close}>
    <div className="panel-heading"><h2 id="exit-title">程序已停止</h2>
    </div>
    <div id="exit-reason" className="exit-reason">
      <strong>{message.title}</strong>
      <p>{message.description}</p>{detail && <p>{detail}</p>}
    </div>
    <div className="editor-actions">
      <button type="button" className="primary" onClick={() => dialog.current?.close()}>确定</button>
    </div>
  </dialog>
}

function App() {
  const backend = useBackend()
  const [demoStations, setStations] = useState(initialStations)
  const stations = connected ? backend.stations : demoStations
  // Start the frontend preview in the resolution-error scenario.
  const [runState, setRunState] = useState<{ running: true } | { running: false; reason?: ExitReason }>(
    { running: false, reason: 'resolution' },
  )
  const running = connected ? backend.state?.running ?? false : runState.running
  const exitReason = connected ? backend.state?.error?.reason : runState.running ? undefined : runState.reason
  const [active, setActive] = useState<number | null>(null)
  const [editing, setEditing] = useState(false)
  const [modeDraft, setModeDraft] = useState<Station | null>(null)
  const activeStation = active === null ? null : stations[active]
  const selected = modeDraft ?? activeStation
  const showNeighbor = selected && (!isEmptyStation(selected) || selected.enabled || selected.queueFinished)
  const queueSlot = active !== null && showNeighbor ? (active % 2 === 0 ? active + 1 : active - 1) : null

  const nextOperation = connected ? backend.nextOperation : nextOperationIndex(stations)

  useEffect(() => {
    if (connected) return
    const interval = window.setInterval(() => setStations(previous => previous.map(station => advanceStation(station, running))), 1000)
    return () => window.clearInterval(interval)
  }, [running])

  useEffect(() => {
    if (active === null || editing) return
    function clearOutside(event: PointerEvent) {
      if (!(event.target instanceof Element) || !event.target.closest('[data-selection-area]')) selectStation(null)
    }
    function clearOnEscape(event: KeyboardEvent) {
      if (event.key === 'Escape' && !document.querySelector(':popover-open, dialog[open]')) selectStation(null)
    }
    document.addEventListener('pointerdown', clearOutside)
    document.addEventListener('keydown', clearOnEscape)
    return () => {
      document.removeEventListener('pointerdown', clearOutside)
      document.removeEventListener('keydown', clearOnEscape)
    }
  }, [active, editing, modeDraft, stations])

  function update(index: number, change: UpdateStation) {
    if (connected) {
      const station = stations[index]
      const changed = change(station)
      return changed === station ? Promise.resolve(false) : backend.savePlan(index, changed,
        !station.enabled && changed.enabled && changed.mode === 'queue' && changed.queueIndex === 0)
    }
    const station = stations[index]
    const changed = change(station)
    const clearingLoop = station.mode === 'loop' && (station.nextItem ?? station.selected) >= 0
      && (changed.nextItem ?? changed.selected) < 0
    if (running && (change === cycleManufacturingMode || clearingLoop)) setRunState({ running: false })
    setStations(previous => previous.map((item, position) => position === index ? changed : item))
    return Promise.resolve(true)
  }

  function updateDetail(change: UpdateStation) {
    if (active === null) return Promise.resolve(false)
    if (!modeDraft) return update(active, change)
    setModeDraft(previous => previous && change(previous))
    return Promise.resolve(true)
  }

  function cycleDetailMode() {
    if (active === null || !activeStation) return
    if (!activeStation.enabled || modeDraft) {
      if (running) {
        if (connected) void backend.send({ action: 'stop' })
        else setRunState({ running: false })
      }
      setModeDraft(previous => cycleManufacturingMode(previous ?? activeStation, true))
    } else {
      void update(active, cycleManufacturingMode)
    }
  }

  function selectStation(index: number | null) {
    if (active !== null && modeDraft?.enabled) {
      void update(active, previous => {
        const { enabled, mode, selected, nextItem, queue, queueIndex, quantityDone, queueFinished } = modeDraft
        const plan = { ...previous, enabled, mode, selected, nextItem, queue, queueIndex, quantityDone, queueFinished }
        return connected ? plan : scheduleQueuedOrLoopItem(plan)
      })
    }
    setModeDraft(null)
    setActive(index)
  }

  async function saveQueue(queue: QueueItem[], openedAt: number) {
    if (active === null) return
    const saved = await updateDetail(station => {
      if (running && producedCount(station) !== openedAt) return station
      if (station.queueFinished && queue.length) {
        return setQueuedBatch(station, [...station.queue.slice(0, station.queueIndex), ...queue], station.queueIndex)
      }
      const quantityDone = queue[0]?.item === currentItem(station)
        ? Math.min(station.quantityDone, queue[0].quantity - 1)
        : 0
      return { ...station, queue: [...station.queue.slice(0, station.queueIndex), ...queue], quantityDone }
    })
    if (saved) setEditing(false)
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
          <label>OCR 程序路径<input placeholder="例如 C:\Program Files\Tesseract-OCR\tesseract.exe"
            key={backend.state?.settings.TESSERACT_PATH}
            defaultValue={backend.state?.settings.TESSERACT_PATH}
            disabled={connected && !backend.state}
            onBlur={event => {
              if (connected && event.currentTarget.value !== backend.state?.settings.TESSERACT_PATH) {
                void backend.send({ action: 'settings', key: 'TESSERACT_PATH', value: event.currentTarget.value })
              }
            }} /></label>
          <div className="setting-option">
            <label><input type="checkbox" checked={connected ? backend.state?.settings.background_mode ?? false : undefined} disabled={connected && !backend.state} onChange={event => { if (connected) void backend.send({ action: 'settings', key: 'background_mode', value: event.currentTarget.checked }) }} /> 后台模式</label>
            <SettingHelp id="background-mode-help" label="后台模式" description="一轮运行结束后会最小化游戏。长时间在后台运行会导致游戏断开网络连接。" />
          </div>
          <div className="setting-option">
            <label><input type="checkbox" checked={connected ? backend.state?.settings.debug_mode ?? false : undefined} disabled={connected && !backend.state} onChange={event => { if (connected) void backend.send({ action: 'settings', key: 'debug_mode', value: event.currentTarget.checked }) }} /> 调试模式</label>
            <SettingHelp id="debug-mode-help" label="调试模式" description="将一轮运行中的所有截图保存在 ./log 文件夹中。" />
          </div>
        </div>
      </div>
    </header>
    {backend.notice && !editing && <div className="service-notice" role="alert">
      <span>{backend.notice}</span><button onClick={backend.clearNotice} aria-label="关闭提示">×</button>
    </div>}
    <main>
      <section className="stations" aria-label="制造部门">
        {connected && !backend.state ? <span role="status">正在读取制造计划…</span> : stations.map((station, index) => <div className="station-slot" key={station.name}>
          <div className={'slot-face station-face' + (queueSlot === index ? ' face-hidden' : '')} inert={queueSlot === index}>
            <StationCard station={station} active={index === active} nextOperation={index === nextOperation}
              select={() => selectStation(active === index ? null : index)} update={change => update(index, change)} />
          </div>
          <div className={'slot-face queue-face' + (queueSlot === index ? '' : ' face-hidden')} inert={queueSlot !== index}>
            {queueSlot === index && selected && active !== null &&
              (isEmptyStation(selected) && !selected.queueFinished && !modeDraft ? <IdleItemList station={selected} choose={item => {
                if (!connected && running) setRunState({ running: false })
                void update(active, station => planFirstItem(station, item))
                selectStation(null)
              }} /> : !selected.enabled && !selected.queueFinished && !hasQueue(selected) ? <section className="station queue-card" data-selection-area aria-label={selected.name + '制造详情'}>
                <div className="queue-card-heading"><h2>{selected.name}制造详情</h2></div>
                <ModeToggle station={selected} cycle={cycleDetailMode} />
              </section> : selected.mode === 'queue' ? <QueueCard key={selected.name} station={selected} edit={() => setEditing(true)}
                cycleMode={cycleDetailMode} update={updateDetail} />
                : <ReplacementCard station={selected} cycleMode={cycleDetailMode} update={updateDetail} />)}
          </div>
        </div>)}
      </section>
    </main>
    <footer>
      <ProductionStats stations={stations} />
      <button className={'run-toggle ' + (running ? 'stop' : 'primary')} disabled={connected && (!backend.state || backend.state.stopping)}
        onClick={() => {
          if (connected) void backend.send({ action: running ? 'stop' : 'start' })
          else setRunState(running ? { running: false } : { running: true })
        }}>
        <span className={'run-icon' + (running ? '' : ' start-icon')} aria-hidden="true" />
        {backend.state?.stopping ? '正在停止' : running ? '停止运行' : '开始运行'}
      </button>
    </footer>
    {exitReason && <ExitDialog reason={exitReason} detail={backend.state?.error?.detail} close={() => {
      if (connected) void backend.send({ action: 'dismiss' })
      else setRunState({ running: false })
    }} />}
    {editing && selected && <QueueEditor station={selected} running={running} saveError={backend.notice} close={() => { backend.clearNotice(); setEditing(false) }} save={saveQueue} />}
  </div>
}

createRoot(document.getElementById('root')!).render(<App />)
