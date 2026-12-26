import { parse } from 'yaml'
import metadata from '../item_metadata.yaml?raw'
import type { Department } from './manufacturing'

type ItemMetadata = { level: number | null; thumbnail: string | null }
const { item_metadata: items } = parse(metadata) as {
  item_metadata: Record<Department, Record<string, ItemMetadata>>
}

export function itemMetadata(department: Department, name: string) {
  return items[department]?.[name]
}
