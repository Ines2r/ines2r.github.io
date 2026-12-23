---
title: "Commodity prices kept rising after US housing turned"
description: "How supply constraints and macroeconomic effects impacted commodity markets during the subprime crisis"
slug: subprime-commodities
date: 2026-12-13
image: cover.png
math: false
categories:
    - Energy_and_Commodities
tags:
    - Macroeconomics
keywords:
    - Economics
    - Commodities
    - Analysis
weight: 2
toc: true
draft: false
---

US house prices started falling in 2006, yet commodity prices kept rising until mid-2008. Monetary policy and investors fleeing credit played a role, but my reading is that they amplified a physical problem: Chinese demand was growing faster than supply could follow. Commodities are financial assets, but also physical goods: it takes around ten years to bring new oil to production, and by 2007 OPEC had almost no spare capacity left to absorb shocks. When physical demand fell in late 2008, prices collapsed.

## 2002-2006 - In the US: cheap money finances American real estate

Following the burst of the dot-com bubble and the 2001 attack, to avoid a recession, the Fed lowers its policy rate down to 1% between 2002 and June 2004.

{{< figpair src="fed-funds-effective" alt="Effective Fed policy rate (fed funds), 2002-2009" caption="Effective Fed policy rate (fed funds), 2002-2009" >}}

This allows households to become homeowners by taking out adjustable-rate mortgages, the emblematic example being the 2/28 structure (fixed teaser rate for 2 years, then 6-month LIBOR + a margin of 5-6 pts). The housing market was bullish and banks lent, requiring the property as collateral. All the more so as these loans were pooled into MBS, sometimes securitized into CDOs, then sold on to investors: banks, pension funds, hedge funds. Fannie Mae and Freddie Mac, to facilitate mortgage lending, bought "conforming" loans (which follow their strict rules), pooled them into MBS while adding a guarantee, then sold them on to financial players. Some players, like AIG, sold CDS en masse to protect super-senior tranches of CDOs. Once the loan was sold on, the intermediary who had granted it no longer carried the risk, which was no incentive to be particularly careful about borrowers' solvency. As long as house prices were rising, the property could be resold and the debt was repaid.

<!--
{{< aside title="Refresher: how short rates, LIBOR and long rates are formed" >}}
the Fed sets a target for its policy rate (see Fed funds chart) (it is a target for the ST interbank lending rate), and it influences it with instruments: it lends to certain institutions at the discount rate and remunerates liquidity at a rate it chooses. LIBOR concerns interbank loans at longer maturities (notably 3-6 months). LIBOR takes into account bank credit risk, liquidity, and rate expectations. Banks pass the resulting costs on to borrowers: low rates encourage projects and employment, savings are less remunerated, which can push people to consume, and this extra demand can then lead to inflation. US short and long rates are determined by the bond market, and the Fed cannot directly influence them. Its impact is indirect: short rates are the rates paid on the coupons issued by the US Treasury at short maturities (a few months to a year), they are strongly linked to the Fed's rates, and anticipate or follow their changes. US long rates concern longer maturities (10-30 years) and take into account expectations of Fed rates, inflation, and a term premium.
{{< /aside >}}
-->

Also, to prevent their currencies from appreciating, the central banks of China and of oil-producing countries invest their surpluses in Treasury bonds and in securities backed by mortgages (MBS). Consequence: the yield on MBS decreases. This demand encourages the supply of credit, since the loans will then be easily sold on. We can see it on the chart below: it represents the gap between the US government's 10-year borrowing rate and the rate American households pay on a mortgage (weekly Freddie Mac survey of about a hundred lenders, who are presented with a typical profile). The plateau between 2004 and 2007 shows investors' appetite for securities backed by agency-guaranteed loans, seen by some foreign investors as slightly better-paying sovereign debt:

{{< figpair src="mortgage-treasury-spread" alt="Spread between the 30-year fixed and the 10-year Treasury, 2002-2009" caption="Spread between the 30-year fixed and the 10-year Treasury, 2002-2009" >}}

When real rates are negative, borrowers repay in devalued money, and the real weight of their debt decreases. Thus, from 2003 to 2005, the incentive to borrow was high, while investing in risk-free ST placements meant losing purchasing power. This necessarily played a role in the US housing boom over this period, and in the craze for subprimes. Low real rates also push commodities up, since storing a commodity ties up capital: a low rate therefore reduces the opportunity cost. Also, in terms of portfolio allocation, short-term government bonds become less rewarding and encourage investors to choose other assets, notably commodities, which protect against inflation.

{{< figpair src="real-policy-rate" alt="Ex-post real policy rate (effective fed funds minus year-on-year CPI), 2002-2010" caption="Policy rate minus inflation, 2002-2010. When real rates are negative, holding cash (ST placements such as T-bills or money market) loses purchasing power" >}}

Over the 2006-2008 period, the real rate is positive, but this monetary effect is dominated by Chinese growth, which pulls commodity prices upward.

On the figure below: during the pre-crisis period, house prices and commodity prices rise together.

{{< figpair src="housing-vs-commodities-real" alt="Case-Shiller 20-city, WTI and IMF all-commodities index, base 100 in January 2002, deflated by CPI, log scale" caption="Case-Shiller 20-city, WTI and IMF all-commodities index, base 100 in January 2002, deflated by CPI, log scale" >}}


## 2006-2007: Rising rates trigger the first defaults

Once growth and employment have picked up again, the Fed normalizes its rates at a "measured pace" from 1% to 5.25% between June 2004 and June 2006.

<!--
{{< figpair src="arm-and-mortgage-rates" alt="6-month Eurodollar in London, 30-year fixed and 10-year Treasury, 2002-2009" caption="6-month Eurodollar in London, 30-year fixed and 10-year Treasury, 2002-2009" >}}
-->

The marginal short rate is multiplied by five; for a loan at the short rate + 5 pts of margin, the post-reset rate rises from 6% to 10.25%: the first defaults arrive, and concern less solvent borrowers who have a 2/28-type loan (or its variants) and have reached their reset. We can see the curve start to take off from the end of 2006:

{{< figpair src="mortgage-delinquency" alt="Delinquency rate on residential mortgages, quarterly" caption="Delinquency rate on residential mortgages, quarterly" >}}

These defaults put more houses up for sale, and therefore tend to lower market values. The two emergency exits (refinancing or selling) get blocked, and millions of Americans lose their homes (which very often remain unsold, and therefore empty).


## 2008: investors flee toxic assets and commodity prices explode

The drop in value of the insured securities first impacts AIG, which has to meet collateral calls (in July 2007, GS demands 1.8 billion dollars from it). In August 2007, the crisis truly begins when BNPP freezes three funds exposed to subprimes. To facilitate interbank lending, the Fed lowers the discount window rate (the rate at which certain institutions can borrow directly from the Fed) as early as August 17, 2007, and lowers its rates from 5.25% to 2% between September 18, 2007 and April 2008. Real rates (short rate - inflation) become negative. Negative real rates mean that a placement in cash or bonds loses purchasing power every year. The dollar then keeps falling, due to a "carry trade" effect: an investor prefers to invest in bonds in other currencies whose rate is higher (over the same period, the ECB was raising its rates).

Although the rise in commodity prices over this period is mainly due to the Chinese growth mentioned in the first part, the depreciation of the dollar also contributed to it. Consumers in other currencies can afford to demand more oil. We can see the correlation below:

{{< figpair src="dollar-and-oil" alt="Dollar major currencies and WTI, base 100 in January 2002, log scale" caption="Dollar major currencies and WTI, base 100 in January 2002, log scale" >}}

On top of that, in the US, food prices soar because of the incentives to produce bioethanol, later reinforced by the Energy Policy Act of August 2005. The price of corn takes off later, at the end of 2006, but probably due to the time needed to build the biofuel plants.

{{< figpair src="commodities-facet" alt="WTI, copper and corn, base 100 in January 2002, deflated by CPI, one panel per commodity" caption="WTI, copper and corn, base 100 in January 2002, deflated by CPI, one panel per commodity" >}}

Another factor: in 2008, investors flee credit, MBS and CDOs, which become toxic and impossible to sell, and then turn to commodities, which reach their peak around July.

At that time, mid-2008, oil was particularly inelastic: it takes around ten years between the decision and production, and moreover, the 90s, with a barrel around $10-20, rather led to underinvestment. Because of the increase in oil demand since 2002, OPEC's spare capacity of 5-6 mb/day was used up and thus fell to 1-2 mb/day in 2007, which is not enough to absorb shocks. These combined factors led to a very sharp rise in food and energy prices, which drove inflation. In July 2008: headline CPI is at 5.6%, and core CPI (excluding energy and food) is at 2.5%. Energy and food explain about 3 points out of the 5.6%, i.e. a little more than half of the observed inflation.

<!--
{{< figpair src="housing-commodities-decoupling" alt="Case-Shiller 20-city and IMF all-commodities index, January 2005 – June 2009, base 100 in January 2002, deflated by CPI" caption="Case-Shiller 20-city and IMF all-commodities index, January 2005 – June 2009, base 100 in January 2002, deflated by CPI" >}}
-->

On the liquidity side, the usual spread between LIBOR and the T-bill market rate diverges: LIBOR becomes significantly higher than T-bills: banks no longer want to lend to each other in the short term, because they fear credit risk and want to protect themselves by keeping their liquidity.

{{< figpair src="ted-spread" alt="Daily TED spread, 2002-2009" caption="Daily TED spread, 2002-2009" >}}

<!--
{{< figpair src="housing-vs-commodities-nominal" alt="Case-Shiller 20-city, WTI and IMF all-commodities index, base 100 in January 2002, nominal, log scale" caption="Case-Shiller 20-city, WTI and IMF all-commodities index, base 100 in January 2002, nominal, log scale" >}}
-->

## Autumn 2008: a way out of the deadlock thanks to the Fed's MBS purchases

A very interesting chart is the Spread between the 30-year fixed and the 10-year Treasury, 2002-2009. It reflects the gap between the government's 10-year borrowing rate and that of households. When the Fed lowers its rates in summer 2007, the gap widens further. Investors start to favor safe placements, and this demand reduces the 10-year Treasury rate. The observed spread shows that the cut in the Fed's policy rate did not allow households to borrow more cheaply. Moreover, for households that already have an adjustable-rate loan, the reference rate is LIBOR, which, because of the crisis, is decorrelated from the Fed's policy rate: thus, the Fed's rate cut in summer 2007 neither makes access to mortgages easier nor lowers adjustable rates.

On November 25, 2008, the Fed announces its decision to buy agency MBS from banks. We then see the spread between the 10-year Treasury and households' 30-year mortgage narrow. A household can once again get a loan at an affordable rate since, on the other side, a buyer is ready to purchase its debt. The purchases started in January 2009, and yet the spread narrows as soon as the announcement is made.

{{< figpair src="mortgage-treasury-spread-recovery" alt="Spread between the 30-year fixed and the 10-year Treasury, 2002-2009, November 2008 - end of 2009 window highlighted" caption="Same spread as above, 30-year fixed minus 10-year Treasury. Highlighted window: from the November 25, 2008 announcement to the end of 2009." >}}

The fall in physical oil demand, combined with the low elasticity of supply and demand, brings prices down after the summer 2008 peak, but following the announcement of the Chinese growth stimulus plan in November 2008, we observe a rebound from the very start of 2009 in commodity prices, which return to their mid-2006 level.

The commodities market was turned upside down, and the players' strategic choices sometimes turned out to be catastrophic: in an upcoming article, we will look at the case of CCGT builders and miners, through the electricity, gas, coal and uranium markets.