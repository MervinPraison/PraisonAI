const { Agent, AgentTeam, tool } = require('praisonai');

require('./cases.cjs')({ Agent, AgentTeam, tool }, require('praisonai/testing'));
