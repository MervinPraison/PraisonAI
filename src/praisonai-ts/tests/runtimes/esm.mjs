import { Agent, AgentTeam, tool } from 'praisonai';
import * as testing from 'praisonai/testing';
import cases from './cases.cjs';

cases({ Agent, AgentTeam, tool }, testing);
