import { test } from '@playwright/test'
import { matrixSession } from './matrixBrowser'

const {create, conditions, extend} = matrixSession('23')
const questions = {
  survey:'Compare the three Gaussian splatting studies. How do their methods address camera alignment, tracking and mapping, or adaptive densification?',
  video:'Do F-16 and ∞-Video both use the same fixed 16 FPS setting? Compare their approaches to retaining temporal information and assess whether this is a matched comparison.',
  proof:'Compare how these formal theorem provers generate or refine proofs. What roles do the models and automation tools play?',
}

test('three Gaussian splatting studies',async({page})=>{
  await create(page,{key:'survey',topic:questions.survey,input:['hong25c','hu25h','zhou25s']})
})

test('video understanding with an unsupported shared condition',async({page})=>{
  await conditions(page,{key:'video',topic:questions.video,input:['li25cg','santos25a']})
})

test('formal proof methods, incremental addition, archival citations',async({page})=>{
  await extend(page,{key:'proof',topic:questions.proof,input:['dong25h','liu25bp'],added:'wang25cb'})
})
