import { useEffect, useMemo, useState } from 'react'
import { initialStations, orderedQueue } from './manufacturing'
import type { Station } from './manufacturing'

const departments = ['tech', 'work', 'medical', 'armor'] as const
type Department = typeof departments[number]
export type ExitReason = 'resolution' | 'page' | 'ocr' | 'runtime'
type Settings = { TESSERACT_PATH: string; background_mode: boolean; debug_mode: boolean }
type Plan = {
  enabled: boolean
  mode: Station['mode']
  selected: string | null
  nextItem: string | null
  queue: { name: string; quantity: number }[]
  quantityDone: number
}
type DepartmentState = Plan & {
  status: Station['status']
  currentItem: string | null
  endsAt: number | null
  options: string[]
  produced: Record<string, number>
  pending: boolean
  planVersion: number
  queueHistory: Plan['queue']
  activeQueueIndex: number | null
  activeQueueUnit: number | null
  queueFinished?: boolean
}
type State = {
  revision: number
  running: boolean
  stopping: boolean
  error: { reason: ExitReason; detail: string } | null
  settings: Settings
  nextDepartment: Department | null
  stations: Record<Department, DepartmentState>
}
type Command =
  | { action: 'start' | 'stop' | 'dismiss' }
  | { action: 'plan'; department: Department; plan: Plan; version: number; restartQueue: boolean }
  | { action: 'settings'; key: keyof Settings; value: string | boolean }

export const connected = document.querySelector('meta[name="deltaforce-backend"]') !== null

const emptyStations: Station[] = initialStations.map(station => ({
  ...station, status: 'unknown', remaining: null, queue: [], produced: [], observedItem: null,
}))

export function useBackend() {
  const [state, setState] = useState<State | null>(null)
  const [notice, setNotice] = useState('')
  const [now, setNow] = useState(Date.now)

  useEffect(() => {
    if (!connected) return
    const cancel = new AbortController()
    let timer: number
    async function poll() {
      try {
        const result = await fetch('/api/state', { signal: cancel.signal, cache: 'no-store' })
        if (!result.ok) throw new Error('无法读取本地 Python 状态。')
        const next: State = await result.json()
        setState(previous => !previous || next.revision > previous.revision ? next : previous)
        setNow(Date.now())
      } catch (error) {
        if (!cancel.signal.aborted) setNotice(error instanceof Error ? error.message : '本地 Python 服务连接中断。')
      } finally {
        if (!cancel.signal.aborted) timer = window.setTimeout(poll, 1000)
      }
    }
    void poll()
    return () => {
      cancel.abort()
      window.clearTimeout(timer)
    }
  }, [])

  async function send(command: Command) {
    try {
      const response = await fetch('/api/command', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(command),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.message ?? '操作未完成。')
      setState(previous => !previous || data.revision >= previous.revision ? data : previous)
      setNow(Date.now())
      setNotice('')
      return true
    } catch (error) {
      setNotice(error instanceof Error ? error.message : '无法连接本地 Python 服务。')
      return false
    }
  }

  const planStations = useMemo(() => !state ? emptyStations : departments.map((dep, index): Station => {
    const data = state.stations[dep]
    const byName = new Map(data.options.map((name, position) => [name, position]))
    return {
      ...initialStations[index],
      options: data.options, enabled: data.enabled, mode: data.mode,
      status: data.status, observedItem: data.currentItem ?? (data.status === 'making' ? '已有物品' : null),
      operationDelay: data.pending ? 1 : null,
      selected: data.selected === null ? -1 : byName.get(data.selected) ?? -1,
      nextItem: data.nextItem === null ? undefined : byName.get(data.nextItem),
      queue: [...(data.queueHistory ?? []), ...data.queue].flatMap(entry => {
        const item = byName.get(entry.name)
        return item === undefined ? [] : [{ item, quantity: entry.quantity }]
      }),
      queueIndex: data.queueHistory?.length ?? 0, quantityDone: data.quantityDone,
      queueFinished: data.queueFinished ?? (!data.enabled && !data.queue.length && Boolean(data.queueHistory?.length)),
      activeQueueIndex: data.activeQueueIndex ?? null, activeQueueUnit: data.activeQueueUnit ?? null,
      produced: data.options.map(name => data.produced[name] ?? 0),
    }
  }), [state])

  const stations = planStations.map((station, index) => {
    const end = state?.stations[departments[index]].endsAt
    const remaining = end == null ? null : Math.max(0, Math.ceil(end - now / 1000))
    if (state?.running === false && station.status === 'making' && remaining === 0) {
      return { ...station, status: 'complete' as const, estimatedCompletion: true, remaining: null }
    }
    return { ...station, remaining }
  })

  function savePlan(index: number, station: Station, restartQueue: boolean) {
    const department = departments[index]
    const version = state?.stations[department].planVersion
    if (version === undefined) return Promise.resolve(false)
    const plan = {
      enabled: station.enabled,
      mode: station.mode,
      selected: station.options[station.selected] ?? null,
      nextItem: station.nextItem === undefined ? null : station.options[station.nextItem],
      queue: orderedQueue(station).map(entry => ({ name: station.options[entry.item], quantity: entry.quantity })),
      quantityDone: station.quantityDone,
    }
    return send({ action: 'plan', department, plan, version, restartQueue })
  }

  return { state, stations, notice, clearNotice: () => setNotice(''), send, savePlan,
    nextOperation: state?.nextDepartment ? departments.indexOf(state.nextDepartment) : -1 }
}
