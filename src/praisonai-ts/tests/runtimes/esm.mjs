import { createRequire } from 'node:module';
import * as praisonai from 'praisonai';
import * as testing from 'praisonai/testing';
import cases from './cases.cjs';

cases(praisonai, testing, async () => createRequire(import.meta.url)('praisonai'));
