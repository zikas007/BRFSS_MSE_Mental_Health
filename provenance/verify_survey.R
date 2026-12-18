# Proposed independent R check: NOT executed. First run export_for_R.py.
library(survey)
options(survey.lonely.psu='average',survey.adjust.domain.lonely=TRUE)
cov <- c('sex','education','income','race','employment','marital','smoking','alcohol','state','diabetes','heart_attack','heart_disease','stroke','arthritis','asthma','kidney','depression','walking','cognitive','errands')
for (yr in c(2019,2023)) {
 d <- read.csv(gzfile(paste0('data/harmonized_',yr,'.csv.gz')))
 for (v in cov) d[[v]] <- factor(d[[v]])
 d$agez <- (d$age-50)/20; d$bmiz <- (d$bmi-27)/10
 d$dosecat <- factor(d$dosecat,levels=0:4)
 d$state_stratum <- interaction(d$state,d$stratum,drop=TRUE)
 des <- svydesign(ids=~psu,strata=~state_stratum,weights=~weight,data=d,nest=TRUE)
 f <- as.formula(paste('mental_days~dosecat+aerobic_corrected+',paste(c(cov,'agez','I(agez^2)','bmiz','I(bmiz^2)'),collapse='+')))
 ok <- complete.cases(model.frame(f,data=d,na.action=na.pass))
 fit <- svyglm(f,design=subset(des,ok),family=gaussian())
 print(yr);print(coef(fit)['dosecat2']);print(sqrt(vcov(fit)['dosecat2','dosecat2']));print(confint(fit))
}
