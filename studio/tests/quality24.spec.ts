import { test } from '@playwright/test'
import { readFileSync } from 'node:fs'
import { matrixSession, type MatrixCase } from './matrixBrowser'

const {create, conditions, extend} = matrixSession('24')
const [hypergraph,audio,continual]:MatrixCase[]=JSON.parse(readFileSync('tests/quality24-cases.json','utf8'))

test('enhanced report compares three hypergraph methods',async({page})=>{
  await create(page,hypergraph)
})

test('enhanced report compares incompatible audio inputs',async({page})=>{
  await conditions(page,audio)
})

test('enhanced report keeps prior evidence when adding a continual learning study',async({page})=>{
  await extend(page,continual)
})
